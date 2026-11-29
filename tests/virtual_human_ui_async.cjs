// Run the real homepage functions against deferred fetches and lightweight DOM
// doubles. No browser, model calls or production records are used.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const html = fs.readFileSync(0, 'utf8');
const begin = html.indexOf('    function updateVirtualHumanInterviewControls()');
const end = html.indexOf('    function renderVirtualHumanResearch(', begin);
assert(begin >= 0 && end > begin);
const code = html.slice(begin, end);

function session(id, status = 'active') {
  return {session_id: id, status, profile: {}, messages: []};
}

function harness() {
  const requests = [];
  const ctx = {
    activeVirtualHumanSessionId: 'A', activeVirtualHumanSessionStatus: 'active',
    virtualHumanSessionRequestSequence: 0, pendingVirtualHumanTurns: new Set(),
    vhQuestionInput: {value: 'question A'}, vhInterviewScenarioInput: {value: 'product A'},
    vhSendQuestionButton: {disabled: false}, vhEndSessionButton: {disabled: false},
    vhInterviewStatus: {textContent: ''}, vhInterviewProfileSelect: {value: 'profile'},
    vhChatHeader: {innerHTML: ''}, vhChatMessages: {innerHTML: '', scrollHeight: 10},
    vhNewSessionButton: {disabled: false}, vhSessionTitleInput: {value: 'title'},
    selectedModelName: () => 'mock', renderVirtualHumanSessions: () => {},
    loadVirtualHumanSessions: async () => {}, setVirtualHumanTab: () => {},
    requestAnimationFrame: fn => fn(), escapeHtml: String, virtualHumanShortId: () => 'VH',
    virtualHumanLocation: () => 'location', formatNumber: String,
    apiErrorMessage: data => data.detail, encodeURIComponent,
    virtualHumanFetch: (url, options) => new Promise(resolve => requests.push({url, options, resolve})),
  };
  vm.createContext(ctx);
  vm.runInContext(code, ctx);
  ctx.requests = requests;
  ctx.reply = (index, id, status = 200) => requests[index].resolve({
    status, ok: status === 200,
    json: async () => status === 200
      ? {session: session(id), validated_output: {}}
      : {detail: status === 409 ? '访谈已结束' : 'request failed'},
  });
  return ctx;
}

(async () => {
  // A's reply must not switch B's header, draft, controls or status back to A.
  for (const status of [200, 409, 500]) {
    const c = harness();
    const sending = c.sendVirtualHumanQuestion();
    assert.equal(c.vhEndSessionButton.disabled, true);
    c.renderVirtualHumanSession(session('B'));
    c.vhQuestionInput.value = 'new draft for B';
    c.vhInterviewStatus.textContent = 'B selected';
    c.reply(0, 'A', status);
    await sending;
    assert.equal(c.activeVirtualHumanSessionId, 'B');
    assert.equal(c.vhQuestionInput.value, 'new draft for B');
    assert.equal(c.vhInterviewStatus.textContent, 'B selected');
    assert.equal(c.vhSendQuestionButton.disabled, false);
    assert.equal(c.pendingVirtualHumanTurns.size, 0);
    assert.equal(c.requests[0].url, '/virtual-humans/sessions/A/messages');
  }

  // Editing a new draft in the same session is also safe. Reopening that
  // session cannot enable a duplicate send or allow it to end mid-request.
  {
    const c = harness();
    const sending = c.sendVirtualHumanQuestion();
    c.renderVirtualHumanSession(session('A'));
    c.vhQuestionInput.value = 'next question';
    await c.sendVirtualHumanQuestion();
    await c.endVirtualHumanInterview();
    assert.equal(c.requests.length, 1);
    assert.equal(c.vhSendQuestionButton.disabled, true);
    c.reply(0, 'A');
    await sending;
    assert.equal(c.vhQuestionInput.value, 'next question');
    assert.equal(c.vhSendQuestionButton.disabled, false);
  }

  // Unchanged submitted text is cleared only for its own successful session.
  {
    const c = harness();
    const sending = c.sendVirtualHumanQuestion();
    c.reply(0, 'A');
    await sending;
    assert.equal(c.vhQuestionInput.value, '');
    assert.equal(c.vhEndSessionButton.disabled, false);
  }

  // A conflict disables an ended session, but a retryable error preserves the
  // original question and re-enables sending. Already-ended sessions never POST.
  for (const status of [409, 404, 500]) {
    const c = harness();
    const sending = c.sendVirtualHumanQuestion();
    c.reply(0, 'A', status);
    await sending;
    assert.equal(c.vhQuestionInput.value, 'question A');
    assert.equal(c.vhSendQuestionButton.disabled, status !== 500);
    assert.equal(c.pendingVirtualHumanTurns.size, 0);
  }
  {
    const c = harness();
    c.renderVirtualHumanSession(session('A', 'ended'));
    await c.sendVirtualHumanQuestion();
    assert.equal(c.requests.length, 0);
  }

  // Two session loads returning out of order leave the latest choice intact.
  {
    const c = harness();
    const first = c.openVirtualHumanSession('B');
    const second = c.openVirtualHumanSession('C');
    assert.equal(c.vhSendQuestionButton.disabled, true);
    c.requests[1].resolve({ok: true, json: async () => session('C')});
    await second;
    c.requests[0].resolve({ok: true, json: async () => session('B')});
    await first;
    assert.equal(c.activeVirtualHumanSessionId, 'C');
  }

  // The previous send returning during B's load must not touch B's draft.
  {
    const c = harness();
    const sending = c.sendVirtualHumanQuestion();
    const opening = c.openVirtualHumanSession('B');
    c.vhQuestionInput.value = 'draft B while loading';
    c.reply(0, 'A');
    await sending;
    assert.equal(c.activeVirtualHumanSessionId, 'B');
    assert.equal(c.vhQuestionInput.value, 'draft B while loading');
    assert.equal(c.vhSendQuestionButton.disabled, true);
    c.requests[1].resolve({ok: true, json: async () => session('B')});
    await opening;
    assert.equal(c.vhSendQuestionButton.disabled, false);
  }
  // A newly created session is also protected from a previous reply while
  // creation is still in flight, including the new question draft.
  {
    const c = harness();
    const sending = c.sendVirtualHumanQuestion();
    const creating = c.startVirtualHumanInterview('new-profile');
    c.vhQuestionInput.value = 'draft for new session';
    c.reply(0, 'A');
    await sending;
    assert.equal(c.activeVirtualHumanSessionId, '');
    assert.equal(c.vhQuestionInput.value, 'draft for new session');
    c.requests[1].resolve({ok: true, json: async () => session('B')});
    await creating;
    assert.equal(c.activeVirtualHumanSessionId, 'B');
    assert.equal(c.vhQuestionInput.value, 'draft for new session');
    assert.equal(c.vhNewSessionButton.disabled, false);
  }
  // Completing A must not enable B's controls if B also has a pending turn.
  {
    const c = harness();
    const first = c.sendVirtualHumanQuestion();
    c.renderVirtualHumanSession(session('B'));
    c.vhQuestionInput.value = 'question B';
    const second = c.sendVirtualHumanQuestion();
    c.reply(0, 'A');
    await first;
    assert.equal(c.vhSendQuestionButton.disabled, true);
    c.reply(1, 'B');
    await second;
    assert.equal(c.vhSendQuestionButton.disabled, false);
  }
  // A stale same-session GET cannot overwrite a freshly saved answer.
  {
    const c = harness();
    const sending = c.sendVirtualHumanQuestion();
    const opening = c.openVirtualHumanSession('A');
    c.reply(0, 'A');
    await sending;
    const header = c.vhChatHeader.innerHTML;
    c.requests[1].resolve({ok: true, json: async () => ({...session('A'), title: 'stale title'})});
    await opening;
    assert.equal(c.vhChatHeader.innerHTML, header);
  }
  console.log('UI async regressions passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
