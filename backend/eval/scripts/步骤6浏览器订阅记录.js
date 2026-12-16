// 在验收页打开订阅之前执行。记录只包含任务定位、事件类型、序号和浏览器时间。
(() => {
  if (window.步骤6订阅记录) return;
  const OriginalEventSource = window.EventSource;
  const records = [];
  let nextConnection = 0;
  window.EventSource = class extends OriginalEventSource {
    constructor(url, options) {
      super(url, options);
      const endpoint = new URL(this.url);
      const match = endpoint.pathname.match(/^\/api\/sessions\/([^/]+)\/tasks\/([^/]+)\/stream$/);
      if (!match || endpoint.origin !== window.location.origin) return;
      const [session, task] = match.slice(1);
      const connection = ++nextConnection;
      const mark = (kind, details = {}) => records.push({
        connection, session, task, kind, received_at: new Date().toISOString(), ...details,
      });
      this.步骤6记录关闭 = () => mark("close");
      mark("start", { after_seq: endpoint.searchParams.get("after_seq") });
      this.addEventListener("open", () => mark("open"));
      this.addEventListener("error", () => mark("error", { ready_state: this.readyState }));
      this.addEventListener("heartbeat", () => mark("heartbeat"));
      this.addEventListener("message", (message) => {
        const { seq, event_type } = JSON.parse(message.data);
        mark("message", { seq, event_type });
      });
    }

    close() {
      this.步骤6记录关闭?.();
      super.close();
    }
  };
  window.步骤6订阅记录 = records;
})();
