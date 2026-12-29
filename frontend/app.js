const $ = id => document.getElementById(id);
const labels=[], current=[], predicted=[], floor=[];
const danger = [];
const chart = new Chart($("frequencyChart"), {
  type:"line",
  data:{labels,datasets:[
    {label:"Current frequency",data:current,borderColor:"#43d9df",borderWidth:2,pointRadius:0,tension:.25},
    {label:"Predicted +15s",data:predicted,borderColor:"#a58bff",borderWidth:1.7,pointRadius:0,borderDash:[5,4],tension:.25},
    {label:"95% conformal floor",data:floor,borderColor:"#ffbd59",borderWidth:1.7,pointRadius:0,tension:.25},
    {label:"49.50 Hz danger",data:danger,borderColor:"#ff5e70",borderWidth:1,pointRadius:0,borderDash:[3,5]}
  ]},
  options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{display:false}},
    scales:{x:{ticks:{color:"#71869a",maxTicksLimit:8},grid:{color:"#1b2a38"}},
      y:{min:48.8,max:50.5,ticks:{color:"#71869a"},grid:{color:"#1b2a38"}}}}
});
let latest = null;

function drawTopology(data){
  const c=$("topology"),ctx=c.getContext("2d"),w=c.width,h=c.height;
  ctx.clearRect(0,0,w,h);
  const nodes=[{x:95,y:145,label:"MAIN GRID",sub:"UTILITY"},{x:300,y:65,label:"SOLAR ARRAY",sub:data?data.solar_kw.toFixed(1)+" kW":"PV"},{x:505,y:145,label:"BATTERY BANK",sub:data&&data.breaker_state==="ISLANDED"?"BACKUP ACTIVE":"STANDBY"},{x:705,y:145,label:"BUILDING LOAD",sub:data?data.load_kw.toFixed(1)+" kW":"DEMAND"}];
  const island=data&&data.breaker_state==="ISLANDED";
  const paths=[[0,2],[1,2],[2,3]];
  paths.forEach(([a,b],idx)=>{
    const n1=nodes[a],n2=nodes[b],active=!(island&&idx===0);
    ctx.beginPath();ctx.moveTo(n1.x+42,n1.y);ctx.lineTo(n2.x-43,n2.y);
    ctx.strokeStyle=active?"#287c82":"#6b4d2c";ctx.lineWidth=2;ctx.setLineDash(active?[]:[5,6]);ctx.stroke();ctx.setLineDash([]);
    if(active){const t=(Date.now()/500+idx*.34)%1;const px=n1.x+42+(n2.x-n1.x-85)*t;
      ctx.beginPath();ctx.arc(px,n1.y,4,0,Math.PI*2);ctx.fillStyle="#55e7dd";ctx.shadowBlur=12;ctx.shadowColor="#43d9df";ctx.fill();ctx.shadowBlur=0;}
  });
  nodes.forEach((n,i)=>{
    ctx.beginPath();ctx.roundRect(n.x-43,n.y-30,86,60,8);ctx.fillStyle="#142535";ctx.fill();ctx.strokeStyle=(island&&i===0)?"#9b6331":"#28535d";ctx.lineWidth=1.5;ctx.stroke();
    ctx.textAlign="center";ctx.fillStyle="#e1edf5";ctx.font="bold 10px Manrope";ctx.fillText(n.label,n.x,n.y-2);
    ctx.fillStyle="#8da4b7";ctx.font="9px DM Mono";ctx.fillText(n.sub,n.x,n.y+15);
  });
  ctx.fillStyle=island?"#ffbd59":"#50e3a4";ctx.font="10px DM Mono";ctx.textAlign="center";
  ctx.fillText(island?"UTILITY TIE OPEN · ISLANDED MODE":"UTILITY TIE CLOSED · GRID PARALLEL",w/2,260);
}

function renderEvents(events){
  $("events").innerHTML=events.length?events.map(e=>`<tr><td>${new Date(e.timestamp).toLocaleTimeString()}</td><td class="trip">${e.event}</td><td>${e.reason}</td><td>${Number(e.frequency_hz).toFixed(3)} Hz</td><td>${Number(e.predicted_floor_hz).toFixed(3)} Hz</td><td>${e.scenario}</td></tr>`).join(""):'<tr><td colspan="6">No breaker trips recorded.</td></tr>';
}

async function poll(){
  try{
    const r=await fetch("/api/tick");if(!r.ok)throw new Error("API "+r.status);const d=await r.json();latest=d;
    $("freq").textContent=d.frequency_hz.toFixed(3);$("forecast").textContent=d.predicted_freq_15s.toFixed(3);
    $("floor").textContent=d.conformal_worst_case_floor.toFixed(3);$("rocof").textContent=d.rocof_hz_s.toFixed(3);
    $("solar").textContent=d.solar_kw.toFixed(1);$("load").textContent=d.load_kw.toFixed(1);
    $("thd").textContent=d.thd_percent.toFixed(1);$("voltage").textContent=d.voltage_v.toFixed(1);
    $("scenarioPill").textContent=d.scenario.toUpperCase().replace("_"," ");
    const badge=$("breakerBadge"),island=d.breaker_state==="ISLANDED";
    badge.className="status "+(island?"islanded":"connected");
    $("breakerText").textContent=island?"ISLANDED · BATTERY BACKUP":"GRID-CONNECTED";
    const label=new Date(d.timestamp).toLocaleTimeString();
    labels.push(label);current.push(d.frequency_hz);predicted.push(d.predicted_freq_15s);
    floor.push(d.conformal_worst_case_floor);danger.push(49.5);
    if(labels.length>60){[labels,current,predicted,floor,danger].forEach(a=>a.shift());}
    chart.update();renderEvents(d.recent_events);drawTopology(d);
    $("clock").textContent=new Date().toLocaleTimeString();
  }catch(e){console.error(e);$("clock").textContent="API DISCONNECTED";}
}

document.querySelectorAll("[data-mode]").forEach(btn=>btn.addEventListener("click",async()=>{
  await fetch("/api/scenario/"+btn.dataset.mode,{method:"POST"});
  document.querySelectorAll("[data-mode]").forEach(b=>b.classList.toggle("active",b===btn));
}));

$("reset").addEventListener("click",async()=>{
  await fetch("/api/reset",{method:"POST"});labels.length=0;current.length=0;predicted.length=0;floor.length=0;danger.length=0;chart.update();
  document.querySelectorAll("[data-mode]").forEach(b=>b.classList.toggle("active",b.dataset.mode==="normal"));
});

setInterval(()=>{if(latest)drawTopology(latest);},80);

async function loadHistoricalEvaluation(){
  const status = $("historicalStatus");

  try{
    const response = await fetch("/api/real-data/evaluation");
    if(!response.ok) throw new Error("Evaluation API returned HTTP " + response.status);

    const data = await response.json();
    const lightgbm = data.lightgbm;
    const baseline = data.persistence_baseline;
    const conformal = data.conformal;
    const period = data.data_period;

    if(!lightgbm || !baseline || !conformal || !period){
      throw new Error("Evaluation artifact is missing required metrics.");
    }

    const improvement = baseline.mae_hz > 0
      ? ((baseline.mae_hz - lightgbm.mae_hz) / baseline.mae_hz) * 100
      : 0;

    $("realMae").textContent = lightgbm.mae_hz.toFixed(5);
    $("baselineMae").textContent = baseline.mae_hz.toFixed(5);
    $("realRmse").textContent = lightgbm.rmse_hz.toFixed(5);
    $("realCoverage").textContent =
      (conformal.empirical_test_coverage * 100).toFixed(2) + "%";
    $("nominalCoverage").textContent =
      "Nominal target: " + (conformal.nominal_confidence * 100).toFixed(0) + "%";
    $("realPeriod").textContent =
      period.start.slice(0,10) + " to " + period.end.slice(0,10);
    $("realObservations").textContent =
      Number(data.raw_observations).toLocaleString();
    $("realSamples").textContent =
      Number(data.sample_count).toLocaleString();
    $("realHorizon").textContent =
      data.forecast_horizon_seconds + " seconds";
    $("realInterval").textContent =
      conformal.mean_interval_width_hz.toFixed(5) + " Hz";
    $("realImprovement").textContent =
      improvement.toFixed(2) + "%";

    status.textContent =
      "Historical evaluation loaded · Chronological 70/15/15 split · "
      + Number(data.split.test).toLocaleString() + " held-out test samples";
    status.className = "historical-status loaded";
  }catch(error){
    console.error("Historical evaluation could not be loaded:", error);
    status.textContent =
      "Historical evaluation unavailable. Check that models/neso/evaluation.json exists.";
    status.className = "historical-status unavailable";
  }
}

loadHistoricalEvaluation();

poll();
setInterval(poll,1000);

(() => {
  "use strict";

  const form = document.getElementById("customerUploadForm");
  if (!form) return;

  const fileInput = document.getElementById("customerFile");
  const horizonInput = document.getElementById("customerHorizon");
  const submitButton = document.getElementById("customerAnalyzeButton");
  const fileName = document.getElementById("customerFileName");
  const statusBox = document.getElementById("customerAnalysisStatus");
  const results = document.getElementById("customerAnalysisResults");

  const authPanel = document.getElementById("customerAuthPanel");
  const loginForm = document.getElementById("customerLoginForm");
  const loginEmail = document.getElementById("customerLoginEmail");
  const loginPassword = document.getElementById("customerLoginPassword");
  const loginButton = document.getElementById("customerLoginButton");

  const registerForm = document.getElementById("customerRegisterForm");
  const registerEmail = document.getElementById("customerRegisterEmail");
  const registerPassword = document.getElementById("customerRegisterPassword");
  const confirmPassword = document.getElementById("customerConfirmPassword");
  const registerButton = document.getElementById("customerRegisterButton");

  const showRegisterButton = document.getElementById("customerShowRegister");
  const showLoginButton = document.getElementById("customerShowLogin");

  const authStatus = document.getElementById("customerAuthStatus");
  const protectedContent = document.getElementById("customerProtectedContent");
  const signedInUser = document.getElementById("customerSignedInUser");
  const logoutButton = document.getElementById("customerLogoutButton");

  let accessToken = null;

  function setAuthMode(mode) {
    const registering = mode === "register";

    loginForm.hidden = registering;
    registerForm.hidden = !registering;

    showRegisterButton.hidden = registering;
    showLoginButton.hidden = !registering;

    authStatus.textContent = registering
      ? "Create your customer account. Passwords must be at least 12 characters."
      : "Sign in with your customer account to continue.";

    authStatus.dataset.status = "";
  }

  function clearAuthentication(message = "Sign in or create an account to continue.") {
    accessToken = null;

    protectedContent.hidden = true;
    authPanel.hidden = false;
    results.hidden = true;

    loginForm.reset();
    registerForm.reset();
    form.reset();

    fileName.textContent = "No dataset selected.";

    setAuthMode("login");

    authStatus.textContent = message;
    authStatus.dataset.status =
      message === "Sign in or create an account to continue." ? "" : "error";
  }

  function setAuthenticated(user) {
    authPanel.hidden = true;
    protectedContent.hidden = false;
    signedInUser.textContent = `Signed in as ${user.email}`;
    authStatus.textContent = "";
  }

  async function readAuthResponse(response) {
    const text = await response.text();

    try {
      return text ? JSON.parse(text) : {};
    } catch {
      throw new Error("The server returned an invalid authentication response.");
    }
  }

  async function activateCustomerSession(candidate) {
    if (typeof candidate !== "string" || !candidate) {
      throw new Error("The authentication response did not include an access token.");
    }

    const meResponse = await fetch("/api/auth/me", {
      headers: {
        Authorization: `Bearer ${candidate}`
      }
    });

    const me = await readAuthResponse(meResponse);

    if (!meResponse.ok || !me.user || !me.user.email) {
      throw new Error("Your session could not be verified. Please sign in again.");
    }

    accessToken = candidate;

    loginPassword.value = "";
    registerPassword.value = "";
    confirmPassword.value = "";

    setAuthenticated(me.user);
  }

  showRegisterButton.addEventListener("click", () => {
    registerEmail.value = loginEmail.value.trim();
    setAuthMode("register");
    registerEmail.focus();
  });

  showLoginButton.addEventListener("click", () => {
    loginEmail.value = registerEmail.value.trim();
    setAuthMode("login");
    loginEmail.focus();
  });

  loginForm.addEventListener("submit", async event => {
    event.preventDefault();

    loginButton.disabled = true;
    loginButton.textContent = "Signing in...";

    authStatus.textContent = "Verifying your account...";
    authStatus.dataset.status = "loading";

    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          email: loginEmail.value.trim(),
          password: loginPassword.value
        })
      });

      const payload = await readAuthResponse(response);

      if (!response.ok) {
        throw new Error(
          typeof payload.detail === "string"
            ? payload.detail
            : "Sign in failed. Check your credentials."
        );
      }

      await activateCustomerSession(payload.access_token);
    } catch (error) {
      accessToken = null;
      authStatus.textContent = error?.message || "Sign in failed.";
      authStatus.dataset.status = "error";
    } finally {
      loginButton.disabled = false;
      loginButton.textContent = "Sign in";
    }
  });

  registerForm.addEventListener("submit", async event => {
    event.preventDefault();

    const email = registerEmail.value.trim();
    const password = registerPassword.value;
    const confirmation = confirmPassword.value;

    if (password.length < 12 || password.length > 128) {
      authStatus.textContent =
        "Password must contain between 12 and 128 characters.";
      authStatus.dataset.status = "error";
      registerPassword.focus();
      return;
    }

    if (password !== confirmation) {
      authStatus.textContent = "The passwords do not match.";
      authStatus.dataset.status = "error";
      confirmPassword.focus();
      return;
    }

    registerButton.disabled = true;
    registerButton.textContent = "Creating account...";

    authStatus.textContent = "Creating your customer account...";
    authStatus.dataset.status = "loading";

    try {
      const response = await fetch("/api/auth/register", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          email,
          password
        })
      });

      const payload = await readAuthResponse(response);

      if (!response.ok) {
        throw new Error(
          typeof payload.detail === "string"
            ? payload.detail
            : `Account creation failed with HTTP ${response.status}.`
        );
      }

      await activateCustomerSession(payload.access_token);
    } catch (error) {
      accessToken = null;
      authStatus.textContent =
        error?.message || "Account creation failed. Please try again.";
      authStatus.dataset.status = "error";
    } finally {
      registerButton.disabled = false;
      registerButton.textContent = "Create account";
    }
  });

  logoutButton.addEventListener("click", async () => {
    const token = accessToken;

    try {
      if (token) {
        await fetch("/api/auth/logout", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${token}`
          }
        });
      }
    } catch {
      // Clear local access even when the server is unreachable.
    } finally {
      clearAuthentication("You have signed out. Sign in to continue.");
    }
  });

  clearAuthentication();

  const moduleIds = {
    data_quality: "customerQuality",
    anomaly_detection: "customerAnomalies",
    forecasting_eligibility: "customerEligibility",
    load_forecasting: "customerLoadForecast",
    renewable_forecasting: "customerRenewableForecast",
    transformer_analysis: "customerTransformer"
  };

  const $ = (tag, className, value) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (value !== undefined && value !== null) {
      element.textContent = String(value);
    }
    return element;
  };

  const formatValue = value => {
    if (value === null || value === undefined) return "—";
    if (typeof value === "boolean") return value ? "Yes" : "No";
    if (typeof value === "number") {
      return Number.isFinite(value) ? Number(value.toFixed(4)).toString() : "—";
    }
    if (typeof value === "string") return value;
    return String(value);
  };

  const formatLabel = value =>
    String(value)
      .replace(/_/g, " ")
      .replace(/\b\w/g, letter => letter.toUpperCase());

  function addStat(parent, label, value) {
    const stat = $("div", "customer-stat");
    stat.append(
      $("span", "customer-stat-label", label),
      $("strong", "customer-stat-value", formatValue(value))
    );
    parent.append(stat);
  }

  function addLine(parent, label, value) {
    const paragraph = $("p");
    paragraph.append(
      $("strong", "", `${label}: `),
      document.createTextNode(formatValue(value))
    );
    parent.append(paragraph);
  }

  function addList(parent, values, emptyMessage = "No items reported.") {
    if (!Array.isArray(values) || values.length === 0) {
      parent.append($("p", "customer-empty", emptyMessage));
      return;
    }

    const list = $("ul");
    values.slice(0, 60).forEach(item => {
      list.append($("li", "", typeof item === "object"
        ? JSON.stringify(item)
        : formatValue(item)));
    });
    if (values.length > 60) {
      list.append($("li", "", `${values.length - 60} additional items omitted.`));
    }
    parent.append(list);
  }

  function addTable(parent, headers, rows) {
    if (!Array.isArray(rows) || rows.length === 0) return;

    const table = $("table");
    const thead = $("thead");
    const headerRow = $("tr");

    headers.forEach(header => headerRow.append($("th", "", header)));
    thead.append(headerRow);
    table.append(thead);

    const tbody = $("tbody");
    rows.slice(0, 100).forEach(row => {
      const tr = $("tr");
      row.forEach(value => tr.append($("td", "", formatValue(value))));
      tbody.append(tr);
    });

    table.append(tbody);
    parent.append(table);
  }

  function renderObject(parent, object, depth = 0) {
    if (object === null || object === undefined) {
      parent.append($("p", "customer-empty", "No result details available."));
      return;
    }

    if (typeof object !== "object") {
      parent.append($("p", "", formatValue(object)));
      return;
    }

    if (depth > 3) {
      parent.append($("p", "customer-empty", "Additional nested details omitted."));
      return;
    }

    const entries = Object.entries(object).slice(0, 35);
    if (!entries.length) {
      parent.append($("p", "customer-empty", "No details reported."));
      return;
    }

    entries.forEach(([key, value]) => {
      if (value === null || value === undefined) return;

      if (Array.isArray(value)) {
        const section = $("div");
        section.append($("strong", "", `${formatLabel(key)} (${value.length})`));
        if (value.length && typeof value[0] === "object" && value[0] !== null) {
          value.slice(0, 8).forEach(item => {
            const itemBox = $("div");
            renderObject(itemBox, item, depth + 1);
            section.append(itemBox);
          });
          if (value.length > 8) {
            section.append($("p", "customer-empty", `${value.length - 8} more entries omitted.`));
          }
        } else {
          addList(section, value);
        }
        parent.append(section);
      } else if (typeof value === "object") {
        const section = $("div");
        section.append($("strong", "", formatLabel(key)));
        renderObject(section, value, depth + 1);
        parent.append(section);
      } else {
        addLine(parent, formatLabel(key), value);
      }
    });

    if (Object.keys(object).length > 35) {
      parent.append($("p", "customer-empty", "Additional fields omitted."));
    }
  }

  function setStatus(element, status) {
    const normalized = String(status || "unknown")
      .toLowerCase()
      .replace(/[^a-z0-9_-]/g, "");
    element.textContent = formatLabel(status || "Unknown");
    element.dataset.status = normalized;
  }

  function renderModule(key, module) {
    const id = moduleIds[key];
    const card = id && document.getElementById(id);
    if (!card) return;

    const statusElement = card.querySelector(".customer-module-status");
    const content = card.querySelector(".customer-module-content");
    content.replaceChildren();

    const status = module?.status || "unknown";
    setStatus(statusElement, status);

    if (module?.reason) addLine(content, "Reason", module.reason);
    if (module?.error) addLine(content, "Error", module.error);

    const data = module?.result;
    if (!data) {
      if (!module?.reason && !module?.error) {
        content.append($("p", "customer-empty", "No result data returned."));
      }
      return;
    }

    switch (key) {
      case "data_quality":
        renderQuality(content, data);
        break;
      case "anomaly_detection":
        renderAnomalies(content, data);
        break;
      case "forecasting_eligibility":
        renderEligibility(content, data);
        break;
      case "load_forecasting":
        renderLoad(content, data);
        break;
      case "renewable_forecasting":
        renderRenewables(content, data);
        break;
      case "transformer_analysis":
        renderTransformers(content, data);
        break;
      default:
        renderObject(content, data);
    }
  }

  function renderQuality(parent, data) {
    addStat(parent, "Quality score", data.quality_score ?? "—");
    addStat(parent, "Rows", data.row_count);
    addStat(parent, "Columns", data.column_count);
    addStat(parent, "Duplicate rows", data.duplicate_rows);
    addStat(parent, "Issues", data.issue_count);

    if (data.severity_counts) renderObject(parent, { severity_counts: data.severity_counts });

    if (data.missing_values) {
      const missing = Object.entries(data.missing_values)
        .filter(([, count]) => Number(count) > 0);
      parent.append($("strong", "", "Missing values"));
      addTable(parent, ["Column", "Missing"], missing);
      if (!missing.length) parent.append($("p", "customer-empty", "No missing values reported."));
    }

    if (Array.isArray(data.issues)) {
      parent.append($("strong", "", "Quality issues"));
      data.issues.slice(0, 30).forEach(issue => {
        const item = $("div");
        addLine(item, issue.severity || "Issue", issue.message || issue.code || "Unspecified issue");
        if (issue.column) addLine(item, "Column", issue.column);
        if (issue.count !== undefined) addLine(item, "Count", issue.count);
        parent.append(item);
      });
      if (!data.issues.length) parent.append($("p", "customer-empty", "No quality issues reported."));
    }

    addLine(parent, "Screening limits configurable", data.thresholds_are_configurable_screening_limits);
  }

  function renderAnomalies(parent, data) {
    addStat(parent, "Anomalies", data.anomaly_count);
    addStat(parent, "Affected rows", data.affected_row_count);

    if (data.severity_counts) renderObject(parent, { severity_counts: data.severity_counts });

    parent.append($("strong", "", "Detection methods"));
    addList(parent, data.detection_methods);

    parent.append($("strong", "", "Findings"));
    if (Array.isArray(data.findings)) {
      data.findings.slice(0, 25).forEach(finding => {
        const item = $("div");
        addLine(item, finding.severity || "Finding", finding.message || finding.code);
        addLine(item, "Field", finding.field || finding.column);
        addLine(item, "Method", finding.method);
        addLine(item, "Count", finding.count);
        if (finding.evidence) renderObject(item, { evidence: finding.evidence });
        parent.append(item);
      });
      if (!data.findings.length) parent.append($("p", "customer-empty", "No findings reported."));
    }

    if (data.interpretation) addLine(parent, "Interpretation", data.interpretation);
    addLine(parent, "Models modified", data.models_modified);
    addLine(parent, "Automatic retraining", data.automatic_retraining);
  }

  function renderEligibility(parent, data) {
    addLine(parent, "Eligibility", data.eligible);
    addLine(parent, "Reason", data.reason);
    addLine(parent, "Rows", data.row_count);
    addLine(parent, "Sampling interval (seconds)", data.sampling_interval_seconds);
    addLine(parent, "Timestamp column", data.timestamp_column);
    addLine(parent, "Minimum observations", data.minimum_observations);
    addLine(parent, "Irregular intervals", data.irregular_interval_count);

    parent.append($("strong", "", "Eligible fields"));
    addList(parent, data.eligible_fields);

    if (data.fields) {
      parent.append($("strong", "", "Field assessment"));
      Object.entries(data.fields).forEach(([field, details]) => {
        const item = $("div");
        addLine(item, field, details.eligible ? "Eligible" : "Not eligible");
        addLine(item, "Valid observations", details.valid_observations);
        addLine(item, "Missing observations", details.missing_observations);
        addLine(item, "Missing fraction", details.missing_fraction);
        if (details.reasons) addList(item, details.reasons);
        parent.append(item);
      });
    }
  }

  function renderForecastRows(parent, forecasts) {
    if (!Array.isArray(forecasts) || forecasts.length === 0) {
      parent.append($("p", "customer-empty", "No forecast steps available."));
      return;
    }

    const rows = forecasts.slice(0, 30).map(item => [
      item.step,
      item.timestamp,
      item.predicted_value ?? item.predicted_generation_kw ?? item.predicted_kw
    ]);
    addTable(parent, ["Step", "Timestamp", "Prediction"], rows);
  }

  function renderLoad(parent, data) {
    addLine(parent, "Forecast status", data.status);
    addLine(parent, "Reason", data.reason);
    addLine(parent, "Target", data.target);
    addLine(parent, "Column", data.column);
    addLine(parent, "Selected method", data.selected_method);

    if (data.horizon) renderObject(parent, { horizon: data.horizon });
    if (data.load_eligibility) renderObject(parent, { load_eligibility: data.load_eligibility });
    if (data.validation_metrics) renderObject(parent, { validation_metrics: data.validation_metrics });
    if (data.lead_metrics) renderObject(parent, { lead_metrics: data.lead_metrics });

    if (data.peak_load) {
      parent.append($("strong", "", "Estimated peak load"));
      renderObject(parent, data.peak_load);
    }

    parent.append($("strong", "", "Forecast steps"));
    renderForecastRows(parent, data.forecasts);

    addLine(parent, "Models modified", data.models_modified);
    addLine(parent, "Automatic retraining", data.automatic_retraining);
    if (data.interpretation) addLine(parent, "Interpretation", data.interpretation);
  }

  function renderRenewables(parent, data) {
    addLine(parent, "Overall status", data.status);
    if (data.horizon) renderObject(parent, { horizon: data.horizon });
    addLine(parent, "Completed fields", (data.completed_fields || []).join(", ") || "None");

    const forecasts = data.forecasts || {};
    ["solar_kw", "wind_kw"].forEach(field => {
      const item = forecasts[field];
      const section = $("div");
      section.append($("strong", "", formatLabel(field)));

      if (!item) {
        section.append($("p", "customer-empty", "No result returned for this field."));
      } else {
        addLine(section, "Status", item.status);
        if (item.reason) addLine(section, "Reason", item.reason);
        addLine(section, "Selected method", item.selected_method);

        if (item.validation_metrics) renderObject(section, { validation_metrics: item.validation_metrics });
        if (item.peak_generation) {
          section.append($("strong", "", "Estimated peak generation"));
          renderObject(section, item.peak_generation);
        }

        renderForecastRows(section, item.forecasts);
      }

      parent.append(section);
    });

    addLine(parent, "Models modified", data.models_modified);
    addLine(parent, "Automatic retraining", data.automatic_retraining);
    if (data.interpretation) addLine(parent, "Interpretation", data.interpretation);
  }

  function renderTransformers(parent, data) {
    addLine(parent, "Transformer count", data.transformer_count);
    addLine(parent, "Unassigned rows", data.unassigned_row_count);

    if (!Array.isArray(data.transformers) || !data.transformers.length) {
      parent.append($("p", "customer-empty", data.message || "No transformer results available."));
      return;
    }

    data.transformers.slice(0, 30).forEach(transformer => {
      const section = $("div");
      section.append($("strong", "", `Transformer: ${formatValue(transformer.transformer_id)}`));
      addLine(section, "Status", transformer.status);
      addLine(section, "Rows", transformer.row_count);

      if (transformer.capacity) renderObject(section, { capacity: transformer.capacity });
      if (transformer.measurements) {
        section.append($("strong", "", "Measurements"));
        renderObject(section, transformer.measurements);
      }
      if (transformer.temperature_rise) {
        section.append($("strong", "", "Temperature rise"));
        renderObject(section, transformer.temperature_rise);
      }
      if (transformer.tap_position) {
        section.append($("strong", "", "Tap position"));
        renderObject(section, { tap_position: transformer.tap_position });
      }
      if (transformer.screening) {
        section.append($("strong", "", "Configured screening"));
        renderObject(section, transformer.screening);
      }
      if (transformer.limitations) {
        section.append($("strong", "", "Limitations"));
        addList(section, transformer.limitations);
      }

      parent.append(section);
    });

    addLine(parent, "Certified health index provided", data.health_index_provided);
    addLine(parent, "Models modified", data.models_modified);
    addLine(parent, "Automatic retraining", data.automatic_retraining);
    if (data.interpretation) addLine(parent, "Interpretation", data.interpretation);
  }

  function renderSummary(response) {
    const dataset = response.dataset || response.analysis?.dataset || {};
    const summary = document.getElementById("customerDatasetSummary");
    summary.replaceChildren();

    addStat(summary, "File", fileInput.files[0]?.name || "Customer dataset");
    addStat(summary, "Rows", dataset.row_count);
    addStat(summary, "Columns", dataset.column_count);
    addStat(summary, "Detected fields",
      Object.keys(dataset.detected_fields || {}).length);

    const execution = response.analysis?.execution_summary || {};
    const executionContainer = document.getElementById("customerExecutionSummary");
    executionContainer.replaceChildren();

    Object.entries(execution).forEach(([key, value]) => {
      if (typeof value === "number" || typeof value === "string") {
        addStat(executionContainer, formatLabel(key), value);
      }
    });

    if (!executionContainer.children.length) {
      executionContainer.append($("p", "customer-empty", "Execution summary not supplied."));
    }

    const processing = response.analysis?.processing || {};
    const processingContainer = document.getElementById("customerProcessingDetails");
    processingContainer.replaceChildren();
    processingContainer.className = "customer-processing-details";

    Object.entries(processing).forEach(([key, value]) => {
      const item = $("div", "customer-processing-item");
      item.append(
        $("span", "", formatLabel(key)),
        $("strong", "", formatValue(value))
      );
      processingContainer.append(item);
    });

    const limitations = document.getElementById("customerLimitations");
    limitations.replaceChildren();
    addList(limitations, response.analysis?.limitations, "No limitations supplied.");

    const modules = response.analysis?.modules || {};
    Object.entries(moduleIds).forEach(([key]) => {
      renderModule(key, modules[key] || {
        status: "not_returned",
        reason: "The API response did not include this module."
      });
    });

    document.getElementById("customerResultTitle").textContent =
      dataset.filename || fileInput.files[0]?.name || "Customer analysis";

    const overall = response.status || response.analysis?.status || "completed";
    setStatus(document.getElementById("customerOverallStatus"), overall);
  }

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileName.textContent = file
      ? `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`
      : "No dataset selected.";
  });

  form.addEventListener("submit", async event => {
    event.preventDefault();

    const file = fileInput.files?.[0];
    if (!file) {
      statusBox.textContent = "Please select a CSV, XLSX, or JSON file.";
      statusBox.dataset.status = "error";
      return;
    }

    const extension = file.name.split(".").pop().toLowerCase();
    if (!["csv", "xlsx", "json"].includes(extension)) {
      statusBox.textContent = "Unsupported file type. Choose CSV, XLSX, or JSON.";
      statusBox.dataset.status = "error";
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    const horizon = horizonInput.value || "short";
    submitButton.disabled = true;
    submitButton.textContent = "Analyzing...";
    results.hidden = true;
    results.querySelectorAll(".customer-module-content").forEach(node => node.replaceChildren());

    statusBox.textContent = "Uploading dataset and running independent analysis modules...";
    statusBox.dataset.status = "loading";

    try {
      const response = await fetch(
        `/api/customer/analyze?horizon_profile=${encodeURIComponent(horizon)}`,
        {
          method: "POST",
          headers: accessToken
            ? { Authorization: `Bearer ${accessToken}` }
            : {},
          body: formData
        }
      );

      if (response.status === 401) {
        clearAuthentication("Your session has expired. Please sign in again.");
        throw new Error("Authentication required. Please sign in again.");
      }

      const responseText = await response.text();
      let payload;

      try {
        payload = JSON.parse(responseText);
      } catch {
        throw new Error(
          response.ok
            ? "The server returned an invalid JSON response."
            : `Analysis request failed with HTTP ${response.status}.`
        );
      }

      if (!response.ok) {
        const detail = payload.detail;
        const message = typeof detail === "string"
          ? detail
          : detail
            ? JSON.stringify(detail)
            : `HTTP ${response.status}`;
        throw new Error(message);
      }

      if (!payload || typeof payload !== "object" || !payload.analysis) {
        throw new Error("The server response did not contain an analysis report.");
      }

      renderSummary(payload);
      results.hidden = false;
      statusBox.textContent = payload.message || "Customer analysis completed. Review module statuses and limitations below.";
      statusBox.dataset.status = "success";
    } catch (error) {
      statusBox.textContent = `Analysis failed: ${error?.message || "Unknown error"}`;
      statusBox.dataset.status = "error";
    } finally {
      submitButton.disabled = false;
      submitButton.textContent = "Analyze customer dataset";
    }
  });
})();
