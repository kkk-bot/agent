(() => {
  const byId = id => document.getElementById(id);
  const panel = byId("researchAgentPanel");
  const form = byId("researchAgentForm");
  const cohorts = byId("researchAgentCohorts");
  const output = byId("researchAgentResult");
  const status = byId("researchAgentStatus");
  const startButton = byId("researchAgentStart");
  const newButton = byId("researchAgentNew");
  const path = byId("researchAgentPath");
  const baseline = byId("researchAgentBase");
  const variant = byId("researchAgentVariant");
  const kind = byId("researchAgentSimulationKind");
  const executionMode = byId("researchAgentMode");
  const apiBase = "/research-agent/runs";
  const storageKey = "research-agent-current-run";
  const phases = {
    processing: "Agent 正在准备研究。虚拟访谈可能需要几分钟。",
    waiting_audience: "请核对目标人群",
    waiting_product: "请补充产品介绍",
    waiting_retry: "访谈需要重试",
    waiting_review: "研究预览已准备好，等待你确认",
    queued: "研究已排队",
    running: "正在运行比较",
    completed: "方案比较已完成",
    partial_failed: "有些比较任务失败",
    failed: "比较任务失败",
  };

  let runId = "";
  let currentState = null;
  let sending = false;
  let timeout = null;
  let choicesRequest = 0;
  let editingScenario = false;
  let sourceDraftId = "";
  let sourcePicker;

  function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  function action(label, handle, disabled = false) {
    const button = node("button", label);
    button.type = "button";
    button.disabled = disabled;
    button.addEventListener("click", handle);
    return button;
  }

  async function request(url, data) {
    const response = await fetch(url, data === undefined ? undefined : {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(data),
    });
    const value = await response.json();
    if (!response.ok) {
      const detail = value.detail;
      const message = Array.isArray(detail)
        ? detail.map(item => item.msg).filter(Boolean).join("；")
        : detail;
      const error = new Error(message || "暂时无法读取研究。");
      error.status = response.status;
      throw error;
    }
    return value;
  }

  function storeRun(id, quick = false) {
    runId = id;
    try {
      if (id) localStorage.setItem(storageKey, id);
      else localStorage.removeItem(storageKey);
    } catch (_) {
      // The URL still identifies this run when storage is unavailable.
    }
    if (!panel.hidden) {
      const params = new URLSearchParams({workspace: "research-agent"});
      if (id) params.set("run", id);
      if (quick) params.set("mode", "simulate");
      history.replaceState(null, "", "#" + params);
    }
  }

  function setOptions(select, rows) {
    const previous = select.value;
    select.replaceChildren(new Option("请选择已确认的方案版本", ""), ...rows.map((item, index) =>
      new Option(item.name + " · v" + item.version_number, String(index))
    ));
    if (previous !== "" && rows[Number(previous)]) select.value = previous;
  }

  let scenarioRows = [];
  async function loadChoices(selectedId = "", selectEditedScenario = false) {
    const serial = ++choicesRequest;
    const checked = selectedId
      ? new Set([selectedId])
      : new Set([...cohorts.querySelectorAll("input:checked")].map(input => input.value));
    startButton.disabled = true;
    try {
      const [data, capabilities] = await Promise.all([
        request("/studies/options"), request(apiBase + "/capabilities").catch(() => ({})),
      ]);
      if (serial !== choicesRequest) return;
      byId("researchAgentWebFields").hidden = !capabilities.web_search;
      cohorts.replaceChildren();
      for (const item of data.cohorts) {
        const label = node("label", undefined, "model-benchmark-option");
        const input = node("input");
        input.type = "checkbox";
        input.value = item.cohort_id;
        input.checked = checked.has(item.cohort_id);
        label.append(input, node("span", item.name + " · " + item.matched_agents + " 个 Agent"));
        cohorts.append(label);
      }
      if (!data.cohorts.length) cohorts.append(node("p", "暂无已保存的人群，可在任务中直接描述。", "status"));
      const oldBaseline = baseline.value === "" ? null : scenarioRows[Number(baseline.value)]?.scenario_version_id;
      const oldVariant = variant.value === "" ? null : scenarioRows[Number(variant.value)]?.scenario_version_id;
      scenarioRows = data.scenarios;
      setOptions(baseline, scenarioRows);
      setOptions(variant, scenarioRows);
      for (const [select, previous] of [[baseline, oldBaseline], [variant, oldVariant]]) {
        const index = scenarioRows.findIndex(item => item.scenario_version_id === previous);
        select.value = index < 0 ? "" : String(index);
      }
      if (selectEditedScenario) {
        const savedId = byId("savedScenarioSelect").value;
        const index = scenarioRows.findIndex(item => item.scenario_id === savedId);
        if (index >= 0) baseline.value = String(index);
      }
      syncPath();
      startButton.disabled = false;
    } catch (error) {
      if (serial === choicesRequest) status.textContent = error.message;
    }
  }

  function syncPath() {
    const compare = path.value === "compare";
    const quick = path.value === "simulate";
    const continuous = quick && kind.value === "continuous";
    byId("researchAgentScenarioFields").hidden = !(compare || quick);
    byId("researchAgentVariantField").hidden = !compare;
    byId("researchAgentBaseLabel").textContent = compare ? "原版" : "已有方案（可选）";
    byId("researchAgentProductFields").hidden = compare || (quick && baseline.value !== "");
    baseline.required = compare;
    byId("researchAgentContinuousFields").hidden = !continuous;
    byId("researchAgentAsOf").required = continuous;
    kind.querySelector('option[value="continuous"]').disabled = !quick;
    if (!quick && kind.value === "continuous") kind.value = "single";
    if (continuous) {
      executionMode.value = "hybrid";
      byId("researchAgentRepeats").value = "1";
      void loadTimelines();
    }
    executionMode.disabled = continuous;
    byId("researchAgentRepeats").disabled = continuous;
  }

  async function loadTimelines() {
    const timeline = byId("researchAgentTimeline");
    try {
      const data = await request("/continuous-simulations");
      const previous = timeline.value;
      timeline.replaceChildren(new Option("新建连续模拟", ""), ...data.map(item =>
        new Option(item.name, item.continuous_simulation_id)));
      timeline.value = [...timeline.options].some(option => option.value === previous) ? previous : "";
    } catch (error) {
      status.textContent = error.message;
    }
  }

  function reset(selectedId = "", quick = false) {
    clearTimeout(timeout);
    storeRun("", quick);
    currentState = null;
    form.hidden = false;
    newButton.hidden = true;
    output.hidden = true;
    output.replaceChildren();
    status.textContent = "";
    form.reset();
    sourceDraftId = "";
    sourcePicker.clear();
    if (quick) path.value = "simulate";
    byId("researchAgentCohortSettings").open = Boolean(selectedId);
    syncPath();
    void loadChoices(selectedId);
  }

  function poll() {
    clearTimeout(timeout);
    if (!panel.hidden && !sending && runId && currentState &&
        ["queued", "running", "processing"].includes(currentState.status)) {
      timeout = setTimeout(refresh, 1700);
    }
  }

  async function refresh() {
    const id = runId;
    if (!id || panel.hidden || sending) return;
    try {
      const state = await request(apiBase + "/" + encodeURIComponent(id));
      if (runId === id && !sending) render(state);
    } catch (error) {
      if (runId !== id || sending) return;
      status.textContent = error.message;
      if (error.status === 404) {
        reset();
        return;
      }
    }
    poll();
  }

  function inputControl(label, value, handle, maxLength = 8000) {
    const wrapper = node("div", undefined, "research-output");
    const field = node("textarea");
    field.maxLength = maxLength;
    field.id = "researchAgentInput-" + output.querySelectorAll("textarea").length;
    field.value = value || "";
    const caption = node("label", label);
    caption.htmlFor = field.id;
    wrapper.append(caption, field);
    return {wrapper, field, submit: () => handle(field.value.trim())};
  }

  function audienceCard(pending) {
    const card = node("section", undefined, "research-card");
    card.append(node("h2", "确认目标人群"));
    const data = pending.preview;
    const filters = data.filters || {};
    const places = [...new Set([filters.province, filters.city, filters.county].filter(Boolean))];
    if (data.matched_agents !== undefined) {
      const dimensions = [places.join(" · ") || "地区不限", filters.age_group ? filters.age_group + " 岁" : "年龄不限",
        filters.year ? "数据年份 " + filters.year : ""];
      const extra = [({female: "女性", male: "男性"})[filters.gender], ({urban: "城镇", rural: "农村"})[filters.urban_rural],
        ({high: "高收入", middle: "中等收入", low: "低收入"})[filters.income_band]];
      card.append(node("p", [...dimensions, ...extra].filter(Boolean).join(" ｜ ")),
          node("p", "匹配 " + data.matched_agents.toLocaleString() + " 个合成 Agent · 权重 " + data.total_weight.toLocaleString(), "status"));
    }
    if (pending.message) card.append(node("p", pending.message, "status"));
    output.append(card);
    const edit = inputControl("继续说明目标人群", "", text => reply("describe_audience", text));
    edit.field.placeholder = "例如：年龄改成 35–44 岁";
    card.append(edit.wrapper);
    const actions = node("div", undefined, "actions");
    actions.append(action("用这组人", () => reply("confirm_audience", ""), !pending.can_confirm),
      action("重新筛选", edit.submit));
    if (pending.can_use_saved) actions.append(action("沿用已保存人群", () => reply("use_saved_audience", "")));
    card.append(actions);
  }

  function outputInterviews(interviews) {
    if (!interviews.length) return;
    const section = node("details", undefined, "research-output");
    section.append(node("summary", "虚拟访谈 · " + interviews.length + " 条回答"));
    for (const [index, item] of interviews.entries()) {
      const row = node("article", undefined, "research-output");
      row.id = "quote-" + item.message_id;
      const source = node("a", "访谈记录");
      source.href = "/virtual-humans/sessions/" + encodeURIComponent(item.session_id);
      source.target = "_blank";
      source.rel = "noopener";
      row.append(node("strong", "访谈 " + (index + 1) + " · " + item.cohort + " · " + item.display_name + " · 第 " + item.round + " 轮"),
        node("p", item.question, "status"), node("p", item.answer, "research-text"), source);
      section.append(row);
    }
    output.append(section);
  }

  function outputWebSources(search) {
    if (!search) return;
    const section = node("details", undefined, "research-output");
    section.append(node("summary", "公开网页来源 · " + search.sources.length + " 条"),
      node("p", search.message, "status"),
      node("p", search.query + " · " + search.provider + " · " + new Date(search.searched_at).toLocaleString(), "status"));
    for (const item of search.sources) {
      const link = node("a", item.title);
      link.href = item.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      const entry = node("article", undefined, "research-output");
      entry.append(link, node("p", item.description, "research-text"));
      if (item.page_date) entry.append(node("p", item.page_date, "status"));
      section.append(entry);
    }
    output.append(section);
  }

  const sourceLabels = {specification: "产品规格", test_report: "测试报告", review: "用户评价", competitor: "竞品资料"};

  function productSourcePicker(getRunId, selected = [], label = "添加产品资料（可选）") {
    const wrapper = node("details", undefined, "research-output");
    const type = node("select");
    for (const [value, label] of Object.entries(sourceLabels)) type.append(new Option(label, value));
    type.setAttribute("aria-label", "产品资料类型");
    const file = node("input");
    file.type = "file";
    file.accept = ".txt,.md";
    file.setAttribute("aria-label", "选择产品资料文件");
    const list = node("div", undefined, "research-output");
    const message = node("p", "", "status");
    message.setAttribute("role", "status");
    let pending = false;
    let documents = [...selected];
    const changed = () => wrapper.dispatchEvent(new Event("sourceschange"));
    const renderList = () => {
      list.replaceChildren();
      for (const document of documents) {
        const item = node("div", undefined, "actions");
        item.append(node("span", document.title + " · " + sourceLabels[document.source_type] + " · v" + document.version));
        item.append(action("移除 " + document.title, () => {
          documents = documents.filter(other => other.source_id !== document.source_id);
          renderList();
          changed();
        }));
        list.append(item);
      }
    };
    const importButton = action("添加资料", async () => {
      const selected = file.files[0];
      if (!selected || selected.size > 128000) {
        message.textContent = "请选择不超过 128 KB 的 .txt 或 .md 文件。";
        return;
      }
      pending = true;
      importButton.disabled = true;
      changed();
      try {
        const content = new TextDecoder("utf-8", {fatal: true}).decode(await selected.arrayBuffer());
        const document = await request(apiBase + "/" + encodeURIComponent(getRunId()) + "/sources", {
          title: selected.name, source_type: type.value, content,
        });
        documents = [...documents.filter(other => other.source_id !== document.source_id), document];
        renderList();
        message.textContent = "已选择 " + document.title + "。";
        file.value = "";
      } catch (error) {
        message.textContent = error.message;
      } finally {
        pending = false;
        importButton.disabled = false;
        changed();
      }
    });
    wrapper.append(node("summary", label), type, file, importButton, message, list);
    renderList();
    return {wrapper, ids: () => documents.map(document => document.version_id), pending: () => pending,
      clear: () => {documents = []; wrapper.open = false; message.textContent = ""; renderList();}};
  }

  function outputProductSources(card, proposal, result = false) {
    const sources = proposal.product_sources;
    if (!sources) return;
    const group = node("details", undefined, "research-output");
    group.append(node("summary", (result ? "资料依据" : "产品资料") + " · " + sources.hits.length + " 条相关片段"));
    if (sources.documents?.length) group.append(node("p", sources.documents.map(doc => doc.title + " v" + doc.version).join("、"), "status"));
    if (sources.status === "unavailable") group.append(node("p", "资料检索暂不可用，可以继续研究。"));
    else if (!sources.hits.length) group.append(node("p", "这次检索没有匹配的资料片段。"));
    const citations = new Set(proposal.cited_chunk_ids || []);
    for (const hit of sources.hits) {
      const line = hit.start_line === hit.end_line ? String(hit.start_line) : hit.start_line + "–" + hit.end_line;
      const item = node("article", undefined, "research-output");
      item.append(node("strong", hit.title + " · " + sourceLabels[hit.source_type] + " · v" + hit.version + " · 第 " + line + " 行"
        + (citations.has(hit.chunk_id) ? " · 已引用" : "")), node("p", hit.content, "research-text"));
      group.append(item);
    }
    card.append(group);
    for (const conflict of proposal.source_conflicts || []) card.append(node("p", conflict, "status"));
  }

  function outputDurationChecks(card, check) {
    if (!check?.claims.length) return;
    const section = node("section", undefined, "research-output");
    section.append(node("h3", "时长声明核验"));
    for (const claim of check.claims) {
      const item = node("article", undefined, "research-output");
      const status = claim.issue ? "待核对" : "已匹配依据";
      item.append(node("strong", claim.label + " · " + status), node("p", claim.statement, "research-text"));
      if (claim.message) item.append(node("p", claim.message, "status"));
      const origin = claim.evidence || claim.reference;
      if (origin) {
        const location = origin.line ? `${origin.title} · v${origin.version} · 第 ${origin.line} 行` : origin.title;
        item.append(node("p", location, "status"), node("p", origin.statement, "research-text"));
      }
      section.append(item);
    }
    card.append(section);
  }

  function preview(state) {
    const proposal = state.proposal;
    const isComparison = state.request.research_mode === "compare" || !proposal.single_scenario;
    const card = node("section", undefined, "research-card");
    output.append(card);
    card.append(node("h2", isComparison ? "比较预览" : "方案预览"), node("p", proposal.reason, "research-text"));
    const mode = {rule: "规则", llm: "LLM", hybrid: "混合"}[proposal.execution_mode];
    const stage = Array.from(byId("researchAgentOutcome").options)
      .find(option => option.value === proposal.protocol.outcome_stage)?.textContent;
    card.append(node("p", [
      "指标 " + stage, "模拟 " + mode + (mode === "规则" ? "" : " · " + proposal.model_name),
      "每格重复 " + proposal.protocol.repeats,
      "任务 " + proposal.task_count,
    ].join(" ｜ "), "status"));
    for (const [index, scenario] of proposal.scenarios.entries()) {
      card.append(node("h3", proposal.single_scenario ? scenario.name : (index === 0 ? "基准 · " : "对照 · ") + scenario.name),
        node("p", scenario.raw_text || "请先填写 Agent 版本文案。", "research-text"));
    }
    if (proposal.fact_change) {
      const {field, before, after} = proposal.fact_change;
      card.append(node("p", (field === "price" ? "售价测试" : "规格测试") + " · " + before + " → " + after, "status"));
    } else if (proposal.shared_product_facts) {
      card.append(node("p", "两版使用同一份商品信息。", "status"));
    }
    if (proposal.change) card.append(node("p", "模型建议 · " + proposal.change));
    if (proposal.cited_message_ids?.length) {
      const sources = node("p", "Agent 版本依据 ", "status");
      for (const [index, id] of proposal.cited_message_ids.entries()) {
        const link = node("a", "[访谈 " + (index + 1) + "] ");
        link.href = "#quote-" + id;
        link.addEventListener("click", event => {
          event.preventDefault();
          const quote = byId("quote-" + id);
          if (quote) {
            quote.closest("details").open = true;
            quote.scrollIntoView({block: "center", behavior: "smooth"});
          }
        });
        sources.append(link);
      }
      card.append(sources);
    }
    if (proposal.protocol.continuous) card.append(node("p", "模拟日期 " + proposal.protocol.continuous.as_of, "status"));
    if (!state.study_run) {
      outputProductSources(card, proposal);
      outputDurationChecks(card, proposal.duration_check);
    }
    for (const warning of proposal.warnings || []) card.append(node("p", warning, "status"));
    const pending = state.pending;
    if (pending?.message) card.append(node("p", pending.message, "status"));
    let variantEditor = null;
    let changeEditor = null;
    const editableScenario = proposal.scenarios[pending?.edit_product ? 0 : 1];
    if (pending?.can_edit) {
      const sharedFacts = Boolean(proposal.shared_product_facts);
      if (sharedFacts) changeEditor = factChangeControl(proposal.fact_change);
      const editorLabel = pending.edit_product ? "完整方案文案" : sharedFacts ? "Agent 版本补充文案" : "完整 Agent 版本文案";
      variantEditor = inputControl(editorLabel, editableScenario.copy_text ?? editableScenario.raw_text,
        text => reply("edit", text, changeEditor?.value()));
      card.append(variantEditor.wrapper);
      if (changeEditor) card.append(changeEditor.wrapper);
      card.append(action("更新预览", variantEditor.submit));
    }
    if (pending?.can_follow_up) {
      const follow = inputControl("补充追问", "", text => reply("follow_up", text), 1000);
      card.append(follow.wrapper, action("继续访谈", follow.submit));
    }
    if (pending?.kind === "review") {
      const actions = node("div", undefined, "actions");
      const approve = action("确认并运行", () => send("/approve", {token: pending.token}), !proposal.approvable);
      const existing = proposal.product_sources?.documents ?? [...new Map(
        (proposal.product_sources?.hits || []).map(hit => [hit.source_id, hit])).values()];
      const picker = productSourcePicker(() => state.run_id, existing, "调整本次产品资料");
      const updateSources = action("更新资料并生成预览", () => reply("replace_sources", "", undefined, picker.ids()), true);
      picker.wrapper.append(updateSources);
      card.append(picker.wrapper);
      const notice = node("span", "先更新预览，再确认你刚修改的文案或资料。", "status");
      notice.hidden = true;
      const initialIds = proposal.product_sources?.version_ids ?? [];
      const updateDirty = () => {
        const currentChange = changeEditor?.value();
        const previousChange = proposal.fact_change;
        const factsDirty = ["field", "before", "after"].some(key => currentChange?.[key] !== previousChange?.[key]);
        const copyDirty = variantEditor && variantEditor.field.value.trim() !== (editableScenario.copy_text ?? editableScenario.raw_text).trim();
        const sourcesDirty = JSON.stringify(picker.ids().sort()) !== JSON.stringify([...initialIds].sort());
        approve.disabled = Boolean(factsDirty || copyDirty || sourcesDirty || picker.pending() || pending.needs_duration_check) || !proposal.approvable;
        updateSources.disabled = !sourcesDirty || picker.pending() || Boolean(factsDirty || copyDirty);
        notice.hidden = !(factsDirty || copyDirty || sourcesDirty);
      };
      if (variantEditor) {
        variantEditor.field.addEventListener("input", updateDirty);
        changeEditor?.wrapper.addEventListener("input", updateDirty);
      }
      picker.wrapper.addEventListener("sourceschange", updateDirty);
      updateDirty();
      if (pending.needs_duration_check) {
        actions.append(node("p", "此预览生成于时长校验更新前。请重新校验后再确认。", "status"),
          action("重新校验预览", () => reply("refresh_duration_check", "")));
      }
      actions.append(approve, notice);
      card.append(actions);
    }
    if (pending?.can_change_audience) {
      const editor = node("details", undefined, "research-output");
      const reselect = inputControl("继续说明目标人群", "", text => reply("describe_audience", text));
      editor.append(node("summary", "调整目标人群"), reselect.wrapper, action("重新筛选", reselect.submit));
      card.append(editor);
    }
  }

  function factChangeControl(current) {
    const wrapper = node("details", undefined, "research-output");
    wrapper.open = Boolean(current);
    const field = node("select");
    field.append(new Option("保持商品事实", ""), new Option("售价", "price"), new Option("规格", "specification"));
    field.value = current?.field || "";
    field.setAttribute("aria-label", "比较变量");
    const terms = node("div", undefined, "simulation-grid");
    const before = node("input");
    const after = node("input");
    for (const [input, label, value] of [[before, "原商品词句", current?.before], [after, "替换成", current?.after]]) {
      input.value = value || "";
      input.maxLength = 240;
      input.setAttribute("aria-label", label);
      input.placeholder = label;
      terms.append(input);
    }
    terms.hidden = !field.value;
    field.addEventListener("input", () => { terms.hidden = !field.value; });
    wrapper.append(node("summary", "指定要测试的商品变化"), field, terms);
    return {wrapper, value: () => field.value ? {field: field.value, before: before.value.trim(), after: after.value.trim()} : null};
  }

  function results(run, card, showScenarioDifferences) {
    const rows = run.comparison?.rows || [];
    if (!rows.length) return;
    const wrap = node("div", undefined, "table-scroll");
    const table = node("table", undefined, "result-table");
    const header = table.createTHead().insertRow();
    const columns = ["人群", "方案", "模拟结果"];
    if (showScenarioDifferences) columns.push("相对基准差值", "相对变化");
    for (const name of columns) {
      header.append(node("th", name));
    }
    const body = table.createTBody();
    for (const row of rows) {
      const probability = Number.isFinite(row.primary_probability) ? (100 * row.primary_probability).toFixed(1) + "%" : "未知";
      const difference = Number.isFinite(row.absolute_difference) ? (100 * row.absolute_difference).toFixed(1) + " 个百分点" : "未知";
      const relative = Number.isFinite(row.relative_change) ? (100 * row.relative_change).toFixed(1) + "%" : "未知";
      const details = [row.cohort_name, row.scenario_name, probability];
      if (showScenarioDifferences) details.push(difference, relative);
      const cells = body.insertRow();
      for (const value of details) cells.insertCell().textContent = value;
    }
    wrap.append(table);
    const note = showScenarioDifferences ? "缺失、失败或零基准对应的无法计算项显示未知。" : "缺失或失败的结果显示未知。";
    card.append(node("p", "合成探索结果 · " + note, "status"), wrap);
    for (const item of run.cells || []) {
      const journey = item.result?.behavior_journey;
      if (!journey) continue;
      const details = node("details", undefined, "research-output");
      details.append(node("summary", item.scenario_name + " · 行为旅程"));
      if (item.result.continuous) {
        const period = item.result.continuous;
        details.append(node("p", "第 " + period.period_number + " 周期 · " + period.as_of));
        const link = node("a", "查看连续模拟记录");
        link.href = "/continuous-simulations/" + encodeURIComponent(period.timeline_id);
        link.target = "_blank";
        link.rel = "noopener";
        details.append(link);
      }
      const stages = node("ul");
      for (const stage of journey.stage_results || []) {
        const value = stage.hybrid_unconditional_probability ?? stage.rule_unconditional_probability;
        stages.append(node("li", stage.label + " · " + (Number.isFinite(value) ? (100 * value).toFixed(1) + "%" : "未知")));
      }
      details.append(stages);
      card.append(details);
    }
  }

  function render(state) {
    currentState = state;
    form.hidden = true;
    output.hidden = false;
    newButton.hidden = false;
    status.textContent = phases[state.status] || state.status;
    if (state.status === "completed" && state.proposal?.single_scenario) {
      status.textContent = state.request.research_mode === "compare" ? "人群比较已完成" : "模拟已完成";
    }
    output.replaceChildren();
    const task = node("section", undefined, "research-card");
    task.append(node("h2", "你的研究任务"), node("p", state.request.question, "research-text"));
    if (state.cohorts.length) {
      const audienceName = state.cohorts.map(item => item.name).join("、");
      task.append(node("p", "目标人群 " + audienceName, "status"));
      byId("appContextCohort").textContent = audienceName;
    }
    output.append(task);
    if (state.status === "waiting_audience") audienceCard(state.pending);
    if (state.status === "waiting_product") {
      const product = inputControl("产品介绍", "", text => reply("provide_product", text));
      output.append(product.wrapper, action("提交产品介绍", product.submit));
    }
    if (state.status === "waiting_retry") {
      output.append(node("p", state.pending.message), action("重试访谈", () => reply("retry", "")));
    }
    outputInterviews(state.interviews);
    outputWebSources(state.market_search);
    if (state.proposal) preview(state);
    if (state.study_run) {
      const run = state.study_run;
      const card = node("section", undefined, "research-card");
      card.append(node("h2", "研究结果"), node("p", "完成 " + run.completed_tasks + " / " + run.total_tasks +
        " 个任务" + (run.failed_tasks ? " · 失败 " + run.failed_tasks : ""), "status"));
      results(run, card, !state.proposal?.single_scenario);
      if (state.proposal) {
        outputProductSources(card, state.proposal, true);
        outputDurationChecks(card, state.proposal.duration_check);
      }
      if (["completed", "partial_failed", "failed"].includes(state.status)) {
        const report = node("a", "下载 HTML 报告");
        report.href = apiBase + "/" + encodeURIComponent(state.run_id) + "/report.html";
        card.append(report);
      }
      output.append(card);
    }
    if (["processing", "queued", "running", "partial_failed", "failed"].includes(state.status)) {
      const actions = node("div", undefined, "actions");
      actions.append(action("恢复执行", () => send("/resume", {}), sending));
      output.append(actions);
    }
  }

  async function send(suffix, payload, isStart = false) {
    if (sending) return;
    const id = runId;
    sending = true;
    const controls = [...output.querySelectorAll("button:not(:disabled)")];
    controls.forEach(button => { button.disabled = true; });
    newButton.disabled = true;
    startButton.disabled = true;
    status.textContent = "正在处理，请等待。虚拟访谈可能需要几分钟。";
    try {
      const state = await request(isStart ? apiBase : apiBase + "/" + encodeURIComponent(id) + suffix, payload);
      if (runId === id) render(state);
    } catch (error) {
      if (runId === id) {
        status.textContent = error.message;
        controls.forEach(button => { button.disabled = false; });
        if (isStart && error.status === 422) storeRun("");
        if (suffix === "/approve" && error.status === 409) setTimeout(refresh, 0);
      }
    } finally {
      sending = false;
      newButton.disabled = false;
      if (!form.hidden) startButton.disabled = false;
      if (currentState && ["processing", "queued", "running"].includes(currentState.status)) {
        setTimeout(refresh, 0);
      }
    }
  }

  function reply(actionName, text, factChange, sourceVersionIds) {
    if (factChange && (!factChange.before || !factChange.after)) {
      status.textContent = "请填写原商品词句和替换后的内容。";
      return;
    }
    if (!["retry", "confirm_audience", "use_saved_audience", "replace_sources", "refresh_duration_check"].includes(actionName) && !text && !factChange) {
      status.textContent = "请输入本次研究需要的内容。";
      return;
    }
    void send("/input", {action: actionName, token: currentState.pending.token, text,
      fact_change: factChange, source_version_ids: sourceVersionIds});
  }

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (sending) return;
    if (sourcePicker.pending()) {
      status.textContent = "资料正在导入，请稍等。";
      return;
    }
    const ids = [...cohorts.querySelectorAll("input:checked")].map(input => input.value);
    const question = byId("researchAgentQuestion").value.trim();
    if (!question || ids.length > 6) {
      status.textContent = "请输入任务，并选择至多 6 组已保存的人群。";
      return;
    }
    const refs = [];
    if (path.value === "compare") {
      if (!baseline.value || baseline.value === variant.value || (!variant.value && ids.length < 2)) {
        status.textContent = "请选择两个不同的方案，或选一个方案和至少两组已保存人群。";
        return;
      }
    }
    const choices = path.value === "compare" ? [baseline, variant] : path.value === "simulate" ? [baseline] : [];
    for (const select of choices.filter(item => item.value !== "")) {
      const {scenario_id, scenario_version_id} = scenarioRows[Number(select.value)];
      refs.push({scenario_id, scenario_version_id});
    }
    const containsExplicitAudience = /[\u4e00-\u9fff]{2,}(?:省|市|区|县)(?!场|民|域|分)|\d+\s*[-–—至]\s*\d+\s*岁/.test(question);
    const audience = !ids.length || containsExplicitAudience ? question : "";
    const explicitProduct = question.match(/产品(?:介绍\s*[：:]|是|为)\s*([^\n]+)/)?.[1] || "";
    const continuous = kind.value === "continuous" ? {
      as_of: byId("researchAgentAsOf").value, timeline_id: byId("researchAgentTimeline").value || null,
      step_months: Number(byId("researchAgentStepMonths").value),
    } : null;
    const id = runId || sourceDraftId || crypto.randomUUID();
    storeRun(id);
    await send("", {
      run_id: id, cohort_ids: ids, question, audience,
      product: refs.length ? "" : byId("researchAgentProduct").value.trim() || explicitProduct,
      source_version_ids: sourcePicker.ids(),
      market_query: byId("researchAgentWebFields").hidden ? "" : byId("researchAgentMarketQuery").value.trim(),
      scenario_refs: refs,
      research_mode: path.value, simulation_kind: kind.value, continuous,
      outcome_stage: byId("researchAgentOutcome").value,
      model_name: byId("appContextModelSelect").value,
      execution_mode: executionMode.value,
      sample_size: Number(byId("researchAgentSampleSize").value),
      repeats: Number(byId("researchAgentRepeats").value),
      use_market_data: byId("researchAgentUseMarket").checked,
      market_as_of: byId("researchAgentMarketAsOf").value || null,
    }, true);
  });

  function open(selectedId, quick = false) {
    if (sending) return;
    if (selectedId) {
      editingScenario = false;
      reset(selectedId);
      return;
    }
    const hash = new URLSearchParams(location.hash.slice(1));
    if (quick || (!hash.get("run") && (hash.get("mode") === "simulate" || hash.get("workspace") === "simulation"))) {
      reset("", true);
      return;
    }
    let previous = hash.get("run") || runId;
    if (editingScenario && !previous) {
      editingScenario = false;
      void loadChoices("", true);
      return;
    }
    if (!previous) {
      try { previous = localStorage.getItem(storageKey); } catch (_) {}
    }
    if (previous) {
      storeRun(previous);
      form.hidden = true;
      status.textContent = "正在读取上次研究…";
      void refresh();
    } else {
      reset();
    }
  }

  newButton.addEventListener("click", () => reset());
  byId("researchAgentSceneEditor").addEventListener("click", () => { editingScenario = true; });
  sourcePicker = productSourcePicker(() => {sourceDraftId ||= crypto.randomUUID(); return sourceDraftId;});
  byId("researchAgentSources").append(sourcePicker.wrapper);
  path.addEventListener("change", syncPath);
  kind.addEventListener("change", syncPath);
  baseline.addEventListener("change", syncPath);
  document.addEventListener("research-agent:open", event => open(event.detail.cohortId, event.detail.quick));
  if (!panel.hidden) open();
})();
