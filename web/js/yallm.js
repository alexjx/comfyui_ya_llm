import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const ollamaNodes = new Set([
  "yaOllamaChat", "yaOllamaChatDual", "yaOllamaGenerate", "yaOllamaDecision", "yaSEGSCaptioner", "yaSEGSCaptionerV2",
]);
const llamaCppNodes = new Set([
  "yaLlamacppGenerate", "yaLlamacppDecision", "yaLlamacppChatDual", "yaLlamacppSEGSCaptioner", "yaLlamacppSEGSCaptionerV2",
]);
const modelWidgetNames = new Set(["model", "model1", "model2"]);
const legacyLlamaGenerateWidgets = [
  "prompt", "model", "seed", "control_after_generate", "temperature", "max_tokens",
  "n_ctx", "n_gpu_layers", "unload_model", "projector", "thinking", "keep_reason",
  "format", "keep_alive", "draft_tokens",
];
const groupedLegacyLlamaGenerateWidgets = [
  "prompt", "model", "projector",
  "seed", "control_after_generate", "temperature", "max_tokens",
  "thinking", "keep_reason", "format",
  "n_ctx", "n_gpu_layers", "draft_tokens", "unload_model", "keep_alive",
];
const legacyLlamaCaptionWidgets = [
  "prompt_template", "model", "projector", "seed", "control_after_generate",
  "temperature", "max_tokens", "n_ctx", "n_gpu_layers", "unload_model",
  "thinking", "keep_reason", "keep_alive", "draft_tokens",
];
const llamaGenerateWidgets = [
  ...groupedLegacyLlamaGenerateWidgets.filter((name) => name !== "keep_alive"),
  "lora", "lora_strength",
];
const llamaCaptionWidgets = legacyLlamaCaptionWidgets
  .filter((name) => name !== "unload_model")
  .map((name) => name === "keep_alive" ? "unload_model" : name);
const llamaDecisionWidgets = [
  "state", "prompt", "mode", "criteria", "model", "cutoff", "unload_model", "timeout",
  "n_ctx", "n_gpu_layers", "projector",
];
const llamaDualWidgets = [
  "system", "prompt1", "prompt2", "model1", "model2", "seed", "control_after_generate",
  "top_k", "top_p", "temperature", "num_ctx", "num_predict", "n_gpu_layers",
  "unload_model", "keep_thinking", "format",
];
const llamaWidgetOrders = new Map([
  ["yaLlamacppGenerate", llamaGenerateWidgets],
  ["yaLlamacppSEGSCaptioner", llamaCaptionWidgets],
  ["yaLlamacppSEGSCaptionerV2", llamaCaptionWidgets],
  ["yaLlamacppDecision", llamaDecisionWidgets],
  ["yaLlamacppChatDual", llamaDualWidgets],
]);
const llamaGenerateWidgetOrder = new Map(llamaGenerateWidgets.map((name, index) => [name, index]));

const migrateLlamaRetention = (info, currentOrder) => {
  let named = info.widgets_values_named;
  if (!named && Array.isArray(info.widgets_values)) {
    const values = info.widgets_values;
    let order = currentOrder;
    if (order === llamaGenerateWidgets) {
      if (typeof values[2] === "number") {
        order = legacyLlamaGenerateWidgets;
      } else if (typeof values[order.indexOf("unload_model") + 1] === "number") {
        order = groupedLegacyLlamaGenerateWidgets;
      }
    } else if (order === llamaCaptionWidgets && typeof values[legacyLlamaCaptionWidgets.indexOf("unload_model")] === "boolean") {
      order = legacyLlamaCaptionWidgets;
    }
    named = Object.fromEntries(order.slice(0, values.length).map((name, index) => [name, values[index]]));
  }
  if (!named) return info;
  const { unload_model: oldUnload, keep_alive: keepAlive, keep, ...widgets } = named;
  // New positional layouts place the checkbox where the old integer was saved.
  const oldKeep = keepAlive ?? keep ?? (typeof oldUnload === "number" ? oldUnload : undefined);
  const unloadModel = oldKeep == null || oldKeep === -2 ? oldUnload !== false : oldKeep !== -1;
  return { ...info, widgets_values_named: { ...widgets, unload_model: unloadModel } };
};

const postJSON = async (path, body) => {
  const options = { method: "POST" };
  if (body !== undefined) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  const response = await api.fetchApi(path, options);
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof result?.error === "string" ? result.error : `HTTP ${response.status}`);
  }
  return result;
};

const isStringList = (list) => Array.isArray(list) && list.every((item) => typeof item === "string");

const fetchModelChoices = async (url, isLlamaCpp) => {
  try {
    const choices = isLlamaCpp
      ? await postJSON("/yallm/get_llamacpp_models")
      : { models: await postJSON("/yallm/get_ollama_models", { url }), projectors: [] };
    if (!isStringList(choices?.models) || !isStringList(choices?.projectors) ||
        (choices.loras !== undefined && !isStringList(choices.loras))) {
      throw new Error("Invalid model list");
    }
    return choices;
  } catch (error) {
    console.error("Ya LLM: Could not refresh models", error);
    return null;
  }
};

// Live nodes, including nodes inside subgraphs.
const registeredNodes = new Map();

app.registerExtension({
  name: "Comfy.yallmNode",

  async refreshComboInNodes() {
    // ComfyUI resets combo options from node definitions before this hook.
    await Promise.all([...registeredNodes.values()].map((refresh) => refresh()));
  },
  
  async beforeRegisterNodeDef(nodeType, nodeData, app) {
    const comfyClass = nodeType?.prototype.comfyClass;
    const isLlamaCpp = llamaCppNodes.has(comfyClass);
    const isLlamaGenerate = comfyClass === "yaLlamacppGenerate";
    const widgetOrder = llamaWidgetOrders.get(comfyClass);
    if (widgetOrder) {
      nodeData.fallbackWidgetsValuesNames = widgetOrder;
      const configure = nodeType.prototype.configure;
      nodeType.prototype.configure = function (info, ...args) {
        return configure.call(this, migrateLlamaRetention(info, widgetOrder), ...args);
      };
    }
    if (isLlamaCpp || ollamaNodes.has(comfyClass)) {
      const originalNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const result = originalNodeCreated?.apply(this, arguments);
        if (isLlamaGenerate) {
          const order = (widget) => llamaGenerateWidgetOrder.get(widget.name) ?? llamaGenerateWidgetOrder.size;
          this.widgets = [...this.widgets].sort((a, b) => order(a) - order(b));
        }
        const urlWidget = this.widgets.find((w) => w.name === "url");
        const dropdowns = this.widgets.filter((w) =>
          modelWidgetNames.has(w.name) || (isLlamaCpp && (w.name === "projector" || w.name === "lora"))
        );
        if (!isLlamaCpp && (!urlWidget || !dropdowns.length)) return result;

        let revision = 0;
        let removed = false;
        const lastChoices = new Map(dropdowns.map((widget) => [widget, [...widget.options.values]]));
        const updateModels = async () => {
          const request = ++revision;
          const url = urlWidget?.value;
          const choices = await fetchModelChoices(url, isLlamaCpp);
          if (removed || request !== revision || url !== urlWidget?.value) return;

          // A failed refresh must not discard the last usable list or selection.
          for (const widget of dropdowns) {
            if (choices !== null) {
              let values = choices.models;
              if (widget.name === "projector") {
                values = Object.hasOwn(nodeData.input?.required ?? {}, widget.name)
                  ? choices.projectors.filter((projector) => projector !== "(none)")
                  : choices.projectors;
              } else if (widget.name === "lora") {
                values = choices.loras ?? lastChoices.get(widget);
              } else if (isLlamaCpp && widget.name === "model2") {
                values = ["(same as model1)", ...values];
              }
              lastChoices.set(widget, values);
              if (!values.includes(widget.value)) widget.value = values[0] ?? "";
            }
            widget.options.values = [...lastChoices.get(widget)];
          }
          this.graph?.setDirtyCanvas(true);
        };
        registeredNodes.set(this, updateModels);

        if (urlWidget) {
          const callback = urlWidget.callback;
          urlWidget.callback = function () {
            callback?.apply(this, arguments);
            return updateModels();
          };
        }
        this.addWidget("button", "Refresh models", null, updateModels, { serialize: false });

        // Configuration restores saved widget values after node creation.
        const onConfigure = this.onConfigure;
        this.onConfigure = function () {
          const result = onConfigure?.apply(this, arguments);
          void updateModels();
          return result;
        };
        const onRemoved = this.onRemoved;
        this.onRemoved = function () {
          removed = true;
          registeredNodes.delete(this);
          return onRemoved?.apply(this, arguments);
        };
        queueMicrotask(() => { if (!removed) void updateModels(); });
        return result;
      };
    }

    // Handle TextTemplate and ImageLister nodes - dynamic inputs
    if (["yaLLMTextTemplate", "yaImageLister"].includes(nodeType?.prototype.comfyClass)) {
      const PREFIX = nodeType.prototype.comfyClass === "yaImageLister" ? "image" : "input";
      const inputNamePattern = new RegExp(`^${PREFIX}_\\d+$`);
      const isDynamicInput = (slot) => !slot.widget && inputNamePattern.test(slot.name);
      const configuringInputs = Symbol("yallmConfiguringInputs");
      const updatingInputs = Symbol("yallmUpdatingInputs");
      const restoredInputNames = Symbol("yallmRestoredInputNames");

      const updateInputs = (node) => {
        if (node[updatingInputs]) return;
        node[updatingInputs] = true;
        try {
          const dynamicInputs = node.inputs.filter(isDynamicInput);
          const lastInput = dynamicInputs[dynamicInputs.length - 1];
          const emptyInput = lastInput && !node.isInputConnected(node.inputs.indexOf(lastInput)) ? lastInput : null;

          // Remove only empty dynamic sockets, leaving one at the end.
          for (let i = node.inputs.length - 1; i >= 0; i--) {
            const slot = node.inputs[i];
            if (isDynamicInput(slot) && !node.isInputConnected(i) && slot !== emptyInput) {
              node.removeInput(i);
            }
          }

          let count = 0;
          for (let i = 0; i < node.inputs.length; i++) {
            const slot = node.inputs[i];
            if (!isDynamicInput(slot)) continue;
            slot.name = `${PREFIX}_${++count}`;
            const type = node.graph ? node.getInputDataType(i) : null;
            if (type != null) slot.type = type;
          }

          const spare = emptyInput || node.addInput(`${PREFIX}_${count + 1}`, "*");
          spare.type = "*";
          spare.color_off = "#666";
          node.graph?.setDirtyCanvas(true);
        } finally {
          node[updatingInputs] = false;
        }
      };

      const onNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const me = onNodeCreated?.apply(this, arguments);
        updateInputs(this);
        return me;
      };

      const configure = nodeType.prototype.configure;
      nodeType.prototype.configure = function (info) {
        // Old clipboard data uses socket indices and may omit the fixed template socket.
        this[restoredInputNames] = PREFIX === "input" && !app.configuringGraph && info.inputs &&
          !info.inputs.some((slot) => slot.name === "template") &&
          info.inputs.every((slot) => slot.link == null)
          ? info.inputs.map((slot) => slot.name)
          : null;

        // Older workflows can have dynamic sockets incorrectly bound to template.
        if (PREFIX === "input" && info.inputs) {
          info.inputs = info.inputs.map((slot) => {
            if (inputNamePattern.test(slot.name) && slot.widget?.name === "template") {
              const input = { ...slot };
              delete input.widget;
              delete input.localized_name;
              return input;
            }
            return slot;
          });
        }

        this[configuringInputs] = true;
        try {
          return configure.apply(this, [info]);
        } finally {
          if (app.configuringGraph) {
            this[configuringInputs] = false;
            this[restoredInputNames] = null;
          } else {
            // Clipboard paste reconnects saved socket indices after configure returns.
            queueMicrotask(() => {
              this[configuringInputs] = false;
              this[restoredInputNames] = null;
              updateInputs(this);
            });
          }
        }
      };

      const onBeforeConnectInput = nodeType.prototype.onBeforeConnectInput;
      nodeType.prototype.onBeforeConnectInput = function (slot_idx, target_slot) {
        const names = this[restoredInputNames];
        if (this[configuringInputs] && names && typeof target_slot === "number") {
          const restoredSlot = this.findInputSlot(names[slot_idx]);
          if (restoredSlot >= 0) slot_idx = restoredSlot;
        }
        return onBeforeConnectInput ? onBeforeConnectInput.call(this, slot_idx, target_slot) : slot_idx;
      };

      const onGraphConfigured = nodeType.prototype.onGraphConfigured;
      nodeType.prototype.onGraphConfigured = function () {
        const me = onGraphConfigured?.apply(this, arguments);
        updateInputs(this);
        return me;
      };

      const onConnectionsChange = nodeType.prototype.onConnectionsChange;
      nodeType.prototype.onConnectionsChange = function (slotType, slot_idx, event, link_info, node_slot) {
        const me = onConnectionsChange?.apply(this, arguments);

        // Restoring slots and links is incomplete until onGraphConfigured.
        if (
          slotType !== 1 || app.configuringGraph || this[configuringInputs] ||
          this[updatingInputs] || !node_slot || !isDynamicInput(node_slot)
        ) {
          return me;
        }

        // A replacement connection may already occupy a disconnected socket.
        updateInputs(this);
        return me;
      };
    }
  },
   
});
