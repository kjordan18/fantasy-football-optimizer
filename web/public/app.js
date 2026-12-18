// Fantasy Football Model web client. Plain JS, no build step.
(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
  const signed = (v, d = 1) => (v > 0 ? "+" : "") + num(v, d);
  const cls = (v) => (v > 0.05 ? "good" : v < -0.05 ? "bad" : "muted");
  // How a manager sees a trade in market terms (value received vs sent, as a share)
  const marketLabel = (v) => (v == null ? "–" : Math.abs(v) < 0.15 ? "Fair" : v > 0 ? `Wins ${Math.round(v * 100)}%` : `Pays ${Math.round(-v * 100)}%`);

  const form = $("#league-form");
  const status = $("#status");
  const goBtn = $("#go");
  const urlInput = $("#league-url");
  let state = { payload: null, data: null };

  urlInput.value = localStorage.getItem("ff_league_url") || "";

  function setStatus(text, kind = "") {
    status.textContent = text;
    status.className = "status " + kind;
  }

  async function post(path, body) {
    const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    let data;
    try { data = await res.json(); } catch { data = { error: `The server returned ${res.status}.` }; }
    if (!res.ok || data.error) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  // Remember which league this device loaded last; open "On your phone?" by default on small screens
  if (window.matchMedia("(max-width: 720px)").matches && !urlInput.value) $("#mobile").open = true;

  async function analyze(teamId, demo = state.payload?.demo && teamId !== undefined) {
    const payload = demo ? { demo: true } : {
      league_url: urlInput.value.trim(),
      espn_s2: $("#espn-s2").value.trim(),
      swid: $("#swid").value.trim(),
    };
    if (teamId) payload.team_id = teamId;
    goBtn.disabled = true;
    demoBtn.disabled = true;
    setStatus(demo ? "Loading the demo league and searching for trades. This takes about 10 seconds."
      : "Pulling your league from ESPN, re-scoring projections and searching for trades. This takes 10 to 40 seconds.", "busy");
    try {
      const data = await post("/api/analyze", payload);
      if (!demo) localStorage.setItem("ff_league_url", payload.league_url);
      state = { payload: { ...payload, team_id: data.league.my_team_id }, data, week: 0 };
      render();
      setStatus(`Done in ${data.seconds}s.`);
      $("#results").hidden = false;
      $("#intro").hidden = true;
      $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      setStatus(err.message, "error");
    } finally {
      goBtn.disabled = false;
      demoBtn.disabled = false;
    }
  }

  const demoBtn = $("#demo");
  form.addEventListener("submit", (e) => { e.preventDefault(); analyze(undefined, false); });
  demoBtn.addEventListener("click", () => analyze(undefined, true));
  $("#my-team").addEventListener("change", (e) => analyze(e.target.value, !!state.payload?.demo));

  document.querySelectorAll(".tabs button").forEach((btn) => btn.addEventListener("click", () => showTab(btn.dataset.tab)));
  function showTab(name) {
    document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    document.querySelectorAll(".panel").forEach((p) => (p.hidden = p.dataset.panel !== name));
  }

  // ------------------------------------------------------------------ helpers
  function table(columns, rows, { rowClass } = {}) {
    if (!rows.length) return `<div class="table-wrap"><div class="empty">Nothing to show.</div></div>`;
    const head = columns.map((c) => `<th class="${c.n ? "n" : ""}">${esc(c.label)}</th>`).join("");
    const body = rows.map((r) => `<tr class="${rowClass ? rowClass(r) : ""}">` + columns.map((c) => {
      const raw = c.get(r);
      const html = c.html ? raw : esc(raw);
      return `<td class="${c.n ? "n" : ""} ${c.cls || ""}">${html}</td>`;
    }).join("") + "</tr>").join("");
    return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
  }
  const posTag = (p) => `<span class="pos">${esc(p)}</span>`;
  const statusTag = (s) => {
    const t = String(s || "").toUpperCase();
    return t && t !== "ACTIVE" && t !== "NORMAL" ? `<span class="tag">${esc(t.replace("INJURY_RESERVE", "IR"))}</span>` : "";
  };
  const playerCell = (r) => `${esc(r.name)}${statusTag(r.status)}`;
  const teamName = (id) => (state.data.league.teams.find((t) => String(t.id) === String(id)) || {}).name || `Team ${id}`;

  // ------------------------------------------------------------------ render
  function render() {
    const d = state.data;
    const L = d.league;
    $("#league-name").textContent = L.name;
    $("#demo-note").hidden = !L.demo;
    const weeks = L.weeks.length ? `weeks ${L.weeks[0]}–${L.weeks[L.weeks.length - 1]}` : "no weeks left";
    $("#league-meta").textContent = `${L.season} season · ${L.teams.length} teams · projecting ${weeks}` +
      (L.playoff_weeks.length ? ` (playoffs ${L.playoff_weeks.join(", ")})` : "") +
      ` · projections updated ${new Date(d.projections.generated_at).toLocaleDateString()}`;
    const sel = $("#my-team");
    sel.innerHTML = (L.my_team_id == null ? `<option value="">Pick your team</option>` : "") +
      L.teams.map((t) => `<option value="${t.id}" ${String(t.id) === String(L.my_team_id) ? "selected" : ""}>${esc(t.name)} (${esc(t.record)})</option>`).join("");
    renderTeam(); renderTrades(); renderSim(); renderRank(); renderPlayers(); renderAbout();
    showTab("team");
  }

  function renderTeam() {
    const p = $('[data-panel="team"]');
    const d = state.data;
    if (!d.my_team) {
      p.innerHTML = `<div class="card">Pick your team in the menu above to see your lineup, waiver moves and trade ideas.</div>`;
      return;
    }
    const m = d.my_team;
    const wk = d.league.weeks[0];
    const missing = d.missing.length ? `<p class="hint">Not in our projection pool (projected 0): ${esc(d.missing.join(", "))}</p>` : "";
    p.innerHTML = `
      <div class="stats">
        <div class="stat"><div class="v">${num(m.lineup_total)}</div><div class="k">Projected starters, week ${wk}</div></div>
        ${m.weeks && m.weeks[0] && m.weeks[0].opponent ? `<div class="stat"><div class="v">${Math.round(m.weeks[0].opponent.win * 100)}%</div><div class="k">Win chance vs ${esc(m.weeks[0].opponent.name)}</div></div>` : ""}
        <div class="stat"><div class="v">${num(m.ros_lineup_points, 0)}</div><div class="k">Rest-of-season starter points</div></div>
        <div class="stat"><div class="v">${rankOf(d.league.my_team_id)}</div><div class="k">Rest-of-season power rank</div></div>
      </div>
      <div id="week-view"></div>
      <h3>Waiver moves</h3>
      <p class="hint">Free-agent swaps that raise your rest-of-season starting lineup the most.</p>
      ${table([
        { label: "Add", get: (r) => `${posTag(r.add.pos)} ${playerCell(r.add)}`, html: true },
        { label: "Drop", get: (r) => `${posTag(r.drop.pos)} ${playerCell(r.drop)}`, html: true },
        { label: "Lineup gain (ROS)", n: true, get: (r) => `<span class="good">${signed(r.gain)}</span>`, html: true },
        { label: `Add's wk ${wk}`, n: true, get: (r) => num(r.add.next) },
      ], m.waiver_moves)}
      <h3>Best available by position</h3>
      ${bestAvailable()}
      ${missing}`;
    renderWeek(state.week ?? 0);
    const link = $("#to-players");
    if (link) link.addEventListener("click", (e) => { e.preventDefault(); showTab("players"); });
  }

  // ---------------------------------------------------------- week by week
  function renderWeek(i) {
    const box = $("#week-view");
    const views = state.data.my_team.weeks || [];
    if (!box || !views.length) return;
    i = Math.max(0, Math.min(i, views.length - 1));
    state.week = i;
    const v = views[i];
    const me = state.data.league.teams.find((t) => String(t.id) === String(state.data.league.my_team_id));
    const first = i === 0;
    const pills = views.map((x, j) => `<button class="wk ${j === i ? "on" : ""}" data-wk="${j}" aria-pressed="${j === i}">
        Wk ${x.week}${x.playoff ? '<span class="po">P</span>' : ""}</button>`).join("");
    const o = v.opponent;
    const pct = (x) => `${Math.round(x * 100)}%`;
    const matchup = o ? `
      <div class="card matchup">
        <div class="side"><div class="tname">${esc(me ? me.name : "You")}</div><div class="big">${num(v.total)}</div>
          <div class="hint">${pct(o.win)} to win</div></div>
        <div class="vs">vs<div class="bar"><span style="width:${pct(o.win)}"></span></div></div>
        <div class="side right"><div class="tname">${esc(o.name)}</div><div class="big">${num(o.total)}</div>
          <div class="hint">${pct(1 - o.win)} to win</div></div>
      </div>` : `
      <div class="card matchup none"><div><div class="big">${num(v.total)}</div><div class="hint">projected starter points</div></div>
        <p class="hint" style="margin:0">${v.playoff ? "No matchup set for you this week: a playoff bye, or the bracket isn't decided yet." : "No matchup scheduled this week."}
        Your projected total ranks #${v.rank} of ${state.data.league.teams.length}.</p></div>`;
    const cols = (withRange) => [
      { label: "Slot", get: (r) => r.slot },
      { label: "Player", get: (r) => playerCell(r) + (r.note ? ` <span class="muted note">${esc(r.note)}</span>` : ""), html: true },
      { label: "Opp", get: (r) => r.opp || "" },
      ...(withRange ? [{ label: "Floor", n: true, get: (r) => num(r.floor) }] : []),
      { label: "Proj", n: true, get: (r) => num(r.next) },
      ...(withRange ? [{ label: "Ceiling", n: true, get: (r) => num(r.ceil) }] : []),
    ];
    const hasRange = first && v.lineup.some((r) => r.floor != null);
    const mine = `<div><h3>${esc(me ? me.name : "Your lineup")}</h3>${table(cols(hasRange), v.lineup)}</div>`;
    const theirs = o ? `<div><h3>${esc(o.name)}</h3>${table(cols(false), o.lineup)}</div>` : "";
    const board = v.scoreboard.length ? table([
      { label: "Team", get: (r) => `${esc(r.a_name)}<br>${esc(r.b_name)}`, html: true },
      { label: "Proj", n: true, get: (r) => `${num(r.a_total)}<br>${num(r.b_total)}`, html: true },
      { label: "Win %", n: true, get: (r) => `${pct(r.a_win)}<br>${pct(1 - r.a_win)}`, html: true },
    ], v.scoreboard, { rowClass: (r) => ([r.a, r.b].map(String).includes(String(state.data.league.my_team_id)) ? "me" : "") })
      : `<div class="table-wrap"><div class="empty">No matchups scheduled for week ${v.week} yet.</div></div>`;
    box.innerHTML = `
      <div class="week-nav">
        <button class="arrow" data-step="-1" ${i === 0 ? "disabled" : ""} aria-label="Previous week">&#8249;</button>
        <div class="pills">${pills}</div>
        <button class="arrow" data-step="1" ${i === views.length - 1 ? "disabled" : ""} aria-label="Next week">&#8250;</button>
      </div>
      <h3 style="margin-top:6px">Week ${v.week}${v.playoff ? " (playoffs)" : ""}</h3>
      ${matchup}
      <div class="${o ? "two-col" : ""}">${mine}${theirs}</div>
      <details class="benchbox" ${first ? "" : ""}><summary>Bench (${v.bench.length})</summary>
        ${table([
          { label: "Player", get: (r) => playerCell(r) + (r.note ? ` <span class="muted note">${esc(r.note)}</span>` : ""), html: true },
          { label: "Pos", get: (r) => posTag(r.pos), html: true },
          { label: "Opp", get: (r) => r.opp || "" },
          { label: `Wk ${v.week}`, n: true, get: (r) => num(r.next) },
          { label: "Rest of season", n: true, get: (r) => num(r.ros) },
        ], v.bench)}</details>
      ${first && v.lineup.some((r) => r.why) ? `<details class="benchbox"><summary>Why these projections</summary>${table([
          { label: "Player", get: (r) => r.name },
          { label: "Matchup notes", get: (r) => r.why || "", cls: "why" }], v.lineup.filter((r) => r.why))}</details>` : ""}
      <h3>League scoreboard, week ${v.week}</h3>
      <p class="hint">Each team's best projected lineup. Win % assumes each player's score varies independently, with the spread the model's floor and ceiling imply.</p>
      ${board}`;
    box.querySelectorAll("[data-wk]").forEach((b) => b.addEventListener("click", () => renderWeek(Number(b.dataset.wk))));
    box.querySelectorAll("[data-step]").forEach((b) => b.addEventListener("click", () => renderWeek(state.week + Number(b.dataset.step))));
  }

  document.addEventListener("keydown", (e) => {
    const panel = $('[data-panel="team"]');
    if (!panel || panel.hidden || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (e.key === "ArrowLeft") renderWeek((state.week ?? 0) - 1);
    if (e.key === "ArrowRight") renderWeek((state.week ?? 0) + 1);
  });

  function bestAvailable() {
    const fas = state.data.free_agents;
    const rows = [];
    for (const pos of ["QB", "RB", "WR", "TE", "K", "D/ST"]) {
      fas.filter((f) => f.pos === pos).sort((a, b) => b.ros - a.ros).slice(0, 3).forEach((f) => rows.push(f));
    }
    const wk = state.data.league.weeks[0];
    return `${table([
      { label: "Player", get: playerCell, html: true },
      { label: "Pos", get: (r) => posTag(r.pos), html: true },
      { label: "Team", get: (r) => r.team },
      ...weekCols(),
      { label: "Rest of season", n: true, get: (r) => num(r.ros) },
      { label: "Value over replacement", n: true, get: (r) => num(r.vor) },
    ], rows)}
    <p class="hint">See every free agent's weekly projections on the <a href="#" id="to-players">Players</a> tab.</p>`;
  }

  function rankOf(teamId) {
    const r = state.data.power_rankings.find((x) => String(x.team_id) === String(teamId));
    return r ? `#${r.rank} of ${state.data.power_rankings.length}` : "–";
  }

  function renderTrades() {
    const p = $('[data-panel="trades"]');
    const m = state.data.my_team;
    if (!m) { p.innerHTML = `<div class="card">Pick your team first.</div>`; return; }
    p.innerHTML = `
      <p class="hint">Trades where your rest-of-season starting lineup gains at least 2 points, the other team's lineup doesn't get worse
        (after both teams make their best waiver moves), and the other manager wouldn't see it as a ripoff in <strong>market value</strong>:
        a blend of draft position (this league's draft, or ESPN ADP), points per game so far, and our rest-of-season outlook.
        "Their view" is how the trade looks to them in market value. Sorted by the smaller of the two lineup gains.</p>
      ${table([
        { label: "Partner", get: (r) => r.partner },
        { label: "You send", get: (r) => r.you_send },
        { label: "You get", get: (r) => r.you_get },
        { label: "Your gain", n: true, get: (r) => `<span class="${cls(r.your_gain)}">${signed(r.your_gain)}</span>`, html: true },
        { label: "Their gain", n: true, get: (r) => `<span class="${cls(r.their_gain)}">${signed(r.their_gain)}</span>`, html: true },
        { label: "Their view", n: true, get: (r) => marketLabel(r.their_market_view) },
        { label: "Your view", n: true, get: (r) => marketLabel(r.your_market_view) },
        { label: "", get: (r) => `<button data-try="${r.partner_id}" data-send='${esc(JSON.stringify(r.send_ids))}' data-get='${esc(JSON.stringify(r.get_ids))}'>Open in simulator</button>`, html: true },
      ], m.trade_ideas)}`;
    p.querySelectorAll("button[data-try]").forEach((b) => b.addEventListener("click", () => {
      renderSim(Number(b.dataset.try), JSON.parse(b.dataset.send), JSON.parse(b.dataset.get));
      showTab("sim");
      evaluateTrade();
    }));
  }

  function renderSim(partnerId, preSend = [], preGet = []) {
    const p = $('[data-panel="sim"]');
    const d = state.data;
    const me = d.league.my_team_id ?? d.league.teams[0].id;
    const other = partnerId ?? d.league.teams.find((t) => String(t.id) !== String(me)).id;
    const opts = (sel) => d.league.teams.map((t) => `<option value="${t.id}" ${String(t.id) === String(sel) ? "selected" : ""}>${esc(t.name)}</option>`).join("");
    p.innerHTML = `
      <p class="hint">Pick players on each side. The trade is scored by how much each team's best starting lineup changes over the rest of the season,
        including drops / pickups to stay at roster size and each team's best waiver moves.</p>
      <div class="sim-grid">
        <div><label for="team-a">Team A</label><select id="team-a">${opts(me)}</select><div class="pick-list" id="list-a"></div></div>
        <div><label for="team-b">Team B</label><select id="team-b">${opts(other)}</select><div class="pick-list" id="list-b"></div></div>
      </div>
      <p><button class="primary" id="eval">Evaluate trade</button></p>
      <div id="sim-out"></div>`;
    const fill = (side, teamId, pre) => {
      const roster = d.rosters[String(teamId)] || [];
      $(`#list-${side}`).innerHTML = roster.map((r) => `<label><input type="checkbox" value="${esc(r.id)}" ${pre.includes(r.id) ? "checked" : ""}>
        ${posTag(r.pos)} ${playerCell(r)} <span class="pts">${num(r.ros)} ROS</span></label>`).join("") || `<div class="empty">Empty roster</div>`;
    };
    fill("a", me, preSend); fill("b", other, preGet);
    $("#team-a").addEventListener("change", (e) => fill("a", e.target.value, []));
    $("#team-b").addEventListener("change", (e) => fill("b", e.target.value, []));
    $("#eval").addEventListener("click", evaluateTrade);
  }

  async function evaluateTrade() {
    const out = $("#sim-out");
    const picked = (side) => [...document.querySelectorAll(`#list-${side} input:checked`)].map((i) => i.value);
    const body = { ...state.payload, team_a: $("#team-a").value, team_b: $("#team-b").value, a_sends: picked("a"), b_sends: picked("b") };
    out.innerHTML = `<p class="status busy">Scoring the trade...</p>`;
    try {
      const r = await post("/api/trade", body);
      const side = (s) => `
        <div class="card">
          <h3 style="margin-top:0">${esc(s.team)}</h3>
          <div class="delta ${cls(s.delta)}">${signed(s.delta)}</div>
          <div class="hint">rest-of-season starter points (${num(s.before, 0)} → ${num(s.after, 0)})</div>
          <ul>
            <li>Sends: ${esc(s.sends.join(", ") || "nothing")}</li>
            <li>Gets: ${esc(s.gets.join(", ") || "nothing")}</li>
            ${s.dropped.length ? `<li>Drops to make room: ${esc(s.dropped.join(", "))}</li>` : ""}
            ${s.added.length ? `<li>Picks up: ${esc(s.added.join(", "))}</li>` : ""}
            ${s.waivers_with_trade.length ? `<li>Waiver moves after: ${esc(s.waivers_with_trade.join("; "))}</li>` : ""}
            <li>Value over replacement: sends ${num(s.vor_sent, 0)}, gets ${num(s.vor_received, 0)}</li>
          </ul>
        </div>`;
      const weekRows = r.weeks.map((w, i) => ({ w, ab: r.a.weekly_before[i], aa: r.a.weekly_after[i], bb: r.b.weekly_before[i], ba: r.b.weekly_after[i] }));
      out.innerHTML = `
        <div class="card"><p class="verdict">${esc(r.verdict.headline)}</p><p class="hint" style="margin:0">${esc(r.verdict.fairness)}</p>
          ${r.market && r.market.a_view != null ? `<p class="hint" style="margin:6px 0 0">Market value (draft position, points per game, outlook):
            ${esc(r.a.team)} ${esc(marketLabel(r.market.a_view).toLowerCase())}, ${esc(r.b.team)} ${esc(marketLabel(r.market.b_view).toLowerCase())}.
            ${r.market.b_view < -0.15 ? `${esc(r.b.team)} would probably say no.` : r.market.a_view < -0.15 ? "You may be able to ask for more." : ""}</p>` : ""}</div>
        <div class="sides">${side(r.a)}${side(r.b)}</div>
        <h3>Starter points by week</h3>
        ${table([
          { label: "Week", get: (x) => x.w + (r.playoff_weeks.includes(x.w) ? " (playoffs)" : "") },
          { label: `${r.a.team} before`, n: true, get: (x) => num(x.ab) },
          { label: "after", n: true, get: (x) => `<span class="${cls(x.aa - x.ab)}">${num(x.aa)}</span>`, html: true },
          { label: `${r.b.team} before`, n: true, get: (x) => num(x.bb) },
          { label: "after", n: true, get: (x) => `<span class="${cls(x.ba - x.bb)}">${num(x.ba)}</span>`, html: true },
        ], weekRows)}`;
    } catch (err) {
      out.innerHTML = `<p class="status error">${esc(err.message)}</p>`;
    }
  }

  function renderRank() {
    const p = $('[data-panel="rank"]');
    const d = state.data;
    p.innerHTML = `
      <p class="hint">Each team's best possible starting lineup, summed over every remaining week.</p>
      ${table([
        { label: "Rank", get: (r) => r.rank },
        { label: "Team", get: (r) => r.team },
        { label: "Record", get: (r) => (d.league.teams.find((t) => t.id === r.team_id) || {}).record || "" },
        { label: "ROS starter points", n: true, get: (r) => num(r.ros_lineup_points) },
        { label: "Per week", n: true, get: (r) => num(r.per_week) },
        { label: "Playoff weeks", n: true, get: (r) => num(r.playoff_points) },
      ], d.power_rankings, { rowClass: (r) => (String(r.team_id) === String(d.league.my_team_id) ? "me" : "") })}
      <h3>Positional scarcity</h3>
      <p class="hint">Replacement = the best free agent at each position. A bigger edge means starters at that position are harder to replace, so they are worth more in trades.</p>
      ${table([
        { label: "Position", get: (r) => posTag(r.position), html: true },
        { label: "Starters league-wide", n: true, get: (r) => num(r.league_starters) },
        { label: "Average starter (ROS)", n: true, get: (r) => num(r.avg_starter) },
        { label: "Replacement (ROS)", n: true, get: (r) => num(r.replacement) },
        { label: "Starter edge", n: true, get: (r) => num(r.starter_edge) },
        { label: "Scarcity index", n: true, get: (r) => num(r.scarcity_index, 2) },
      ], d.scarcity)}`;
  }

  // One column per remaining week (opponent shown on hover)
  function weekCols(r0) {
    return state.data.league.weeks.map((w, i) => ({
      label: `Wk ${w}`, n: true,
      get: (r) => `<span title="${esc((r.wk_opp || [])[i] ? "vs " + r.wk_opp[i] : "bye / out")}">${num((r.wk || [])[i])}</span>`, html: true,
    }));
  }

  function renderPlayers() {
    const p = $('[data-panel="players"]');
    const d = state.data;
    const all = [];
    for (const [tid, roster] of Object.entries(d.rosters)) roster.forEach((r) => all.push({ ...r, owner: teamName(tid) }));
    d.free_agents.forEach((r) => all.push({ ...r, owner: "Free agent" }));
    const weeks = d.league.weeks;
    p.innerHTML = `
      <p class="hint">Our projection for every player in the league and the free-agent pool, each remaining week. Hover a number for the opponent.
        Click a week to sort by it.</p>
      <div class="filter">
        <input id="pf-q" type="search" placeholder="Search players">
        <select id="pf-pos"><option value="">All positions</option>${["QB", "RB", "WR", "TE", "K", "D/ST"].map((x) => `<option>${x}</option>`).join("")}</select>
        <select id="pf-own"><option value="fa">Free agents</option><option value="">Everyone</option><option value="rostered">Rostered</option></select>
        <select id="pf-sort"><option value="ros">Sort: rest of season</option>${weeks.map((w, i) => `<option value="${i}">Sort: week ${w}</option>`).join("")}</select>
      </div>
      <div id="pf-out"></div>`;
    const draw = () => {
      const q = $("#pf-q").value.trim().toLowerCase();
      const pos = $("#pf-pos").value;
      const own = $("#pf-own").value;
      const sort = $("#pf-sort").value;
      const key = (r) => (sort === "ros" ? r.ros : (r.wk || [])[Number(sort)] ?? 0);
      const rows = all.filter((r) => (!q || r.name.toLowerCase().includes(q)) && (!pos || r.pos === pos) &&
        (!own || (own === "fa") === (r.owner === "Free agent"))).sort((a, b) => key(b) - key(a)).slice(0, 250);
      $("#pf-out").innerHTML = table([
        { label: "Player", get: playerCell, html: true },
        { label: "Pos", get: (r) => posTag(r.pos), html: true },
        { label: "NFL", get: (r) => r.team },
        { label: "Fantasy team", get: (r) => r.owner },
        ...weekCols(),
        { label: "ROS", n: true, get: (r) => num(r.ros) },
        { label: "VOR", n: true, get: (r) => num(r.vor) },
      ], rows);
      $("#pf-out").querySelectorAll("th").forEach((th, idx) => {
        const wi = idx - 4;
        if (wi >= 0 && wi < weeks.length) { th.style.cursor = "pointer"; th.addEventListener("click", () => { $("#pf-sort").value = String(wi); draw(); }); }
        if (wi === weeks.length) { th.style.cursor = "pointer"; th.addEventListener("click", () => { $("#pf-sort").value = "ros"; draw(); }); }
      });
    };
    ["#pf-q", "#pf-pos", "#pf-own", "#pf-sort"].forEach((sel) => $(sel).addEventListener("input", draw));
    draw();
  }

  function renderAbout() {
    const p = $('[data-panel="about"]');
    const b = state.data.projections.benchmark;
    const bench = b ? `
      <h3>Accuracy vs ESPN on finished weeks</h3>
      <p class="hint">Average miss in fantasy points per player-week (lower is better), fantasy-relevant players, walk-forward
        (each week predicted only from earlier data). ESPN's projections are a benchmark only; they are never a model input.</p>
      ${table([
        { label: "Position", get: (r) => posTag(r.position), html: true },
        { label: "Player-weeks", n: true, get: (r) => r.n.toLocaleString() },
        { label: "Our miss", n: true, get: (r) => num(r.mae_ours, 2) },
        { label: "ESPN miss", n: true, get: (r) => num(r.mae_espn, 2) },
        { label: "Result", get: (r) => r.winner },
      ], b)}` : "";
    p.innerHTML = `
      <div class="card">
        <h2>About the model</h2>
        <p>Every week the model projects the whole fantasy-relevant player pool from nflverse play-by-play and player stats (2018 on):</p>
        <ul>
          <li><strong>Per-channel gradient boosting.</strong> One model per position per scoring channel (passing yards, rushing TDs, receptions,
            sacks, field goals...), trained on 3- and 6-game trailing form and what each opponent has allowed. Channels are summed into a projection,
            which is what lets it re-score cleanly for any league.</li>
          <li><strong>Matchup layer.</strong> Vegas implied totals, target and carry shifts when teammates are out, offensive line and pass-rush unit ratings,
            rest and travel. Feature groups are kept per position only if they lower the error in a held-out backtest.</li>
          <li><strong>Weather.</strong> Forecast wind, temperature and precipitation multipliers for outdoor games.</li>
          <li><strong>Floor and ceiling</strong> come from the model's historical miss distribution by position and projection size.</li>
          <li><strong>Lineups and trades.</strong> Each week's best lineup is an assignment problem (Hungarian algorithm) over your league's real slots.
            A trade is scored by the change in both teams' rest-of-season starting lineups, after roster-size moves and waiver pickups.</li>
        </ul>
        <p class="hint">Projections for ${esc(state.data.league.season)} were last updated ${esc(new Date(state.data.projections.generated_at).toLocaleString())},
          starting with week ${esc(state.data.projections.start_week)}.</p>
        ${bench}
      </div>`;
  }
})();
