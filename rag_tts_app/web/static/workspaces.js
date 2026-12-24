// Fills <select id="workspace_id"> with the RAG service's workspaces (GET {API_PREFIX}/rag/workspaces),
// labelled by name. The server's default workspace (data-default) is preselected. If the list cannot
// be loaded, the select keeps its server-rendered default option, so requests still work.
(() => {
  const select = document.getElementById("workspace_id");
  if (!select || select.tagName !== "SELECT") return;
  const wanted = select.dataset.default || select.value;
  fetch(`${window.API_PREFIX || ""}/rag/workspaces`)
    .then(async (resp) => {
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || resp.statusText);
      if (!Array.isArray(data) || !data.length) return;
      select.innerHTML = "";
      for (const ws of data) {
        const id = ws.workspace_id || ws.id || "";
        if (!id) continue;
        const option = document.createElement("option");
        option.value = id;
        option.textContent = ws.name ? `${ws.name} (${id})` : id;
        option.selected = id === wanted;
        select.appendChild(option);
      }
    })
    .catch((err) => console.warn("workspace list:", err));
})();
