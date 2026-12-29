// Lets web/index.html run inside Streamlit. The page calls fetch("/api/..."), as it
// does locally; here those calls go to Python through Streamlit's component messages.
(() => {
  const send = (type, data) => window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, "*");
  const reply = (obj) => new Response(JSON.stringify(obj), { headers: { "Content-Type": "application/json" } });
  let gotConfig;
  const config = new Promise((resolve) => { gotConfig = resolve; });
  let waiting = null; // { id, resolve } for the one run in progress

  window.addEventListener("message", (e) => {
    if (e.source !== window.parent || e.data?.type !== "streamlit:render") return;
    const { config: cfg, response } = e.data.args;
    gotConfig(cfg);
    if (waiting && response?.id === waiting.id) {
      waiting.resolve(response.result);
      waiting = null;
    }
  });

  const run = (body) => new Promise((resolve) => {
    const id = body.run_id;
    waiting = { id, resolve };
    send("streamlit:setComponentValue", { value: { id, body }, dataType: "json" });
    setTimeout(() => {
      if (waiting?.id !== id) return;
      waiting = null;
      resolve({ ok: false, stopped: true, error: "The demo didn't answer. Reload the page and try again.", failures: [], steps: [] });
    }, 30000);
  });

  window.fetch = async (url, options) => {
    if (url === "/api/config") return reply(await config);
    if (url === "/api/run") {
      const { message, schema, run_id } = JSON.parse(options.body);
      return reply(await run({ message, schema, run_id }));
    }
    return reply({});
  };
  send("streamlit:componentReady", { apiVersion: 1 });
})();
