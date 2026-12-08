import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { test } from 'node:test';

const source = fs.readFileSync(new URL('../web/js/yallm.js', import.meta.url), 'utf8').replace(/^import .*;\n/gm, '');
const flush = () => new Promise(setImmediate);
const combo = (name, value = 'saved', values = [value]) => ({ name, value, options: { values } });

async function setup(comfyClass = 'yaOllamaDecision', { required = [], widgets } = {}) {
  let extension;
  const requests = [];
  const app = {
    registerExtension(value) { extension = value; },
  };
  const fetch = (path, options) => new Promise(resolve => {
    const body = options.body ? JSON.parse(options.body) : {};
    requests.push({ path, method: options.method, url: body.url,
      finish(result, ok = true) { resolve({ ok, status: 503, json: async () => result }); } });
  });
  vm.runInNewContext(source, {
    app, api: { fetchApi: fetch },
    console: { debug() {}, error() {} }, queueMicrotask,
    fetch,
  });
  class TestNode {
    buttons = {};
    configure(info) { this.configured = info; }
    addWidget(type, name, value, callback, options) {
      const widget = { callback, options };
      this.buttons[name] = widget;
      if (name === 'Refresh models') this.button = widget;
      return widget;
    }
  }
  TestNode.prototype.comfyClass = comfyClass;
  const nodeData = { input: { required: Object.fromEntries(required.map(name => [name, []])) } };
  await extension.beforeRegisterNodeDef(TestNode, nodeData, app);
  const node = new TestNode();
  const url = { name: 'url', value: 'server-a' };
  const model = combo('model');
  node.widgets = widgets ?? [url, model];
  node.onNodeCreated?.();
  await flush();
  return { node, url, model, requests, extension, nodeData };
}

test('newest server wins even when older requests finish last', async () => {
  const { url, model, requests } = await setup();
  url.value = 'server-b';
  const refresh = url.callback();
  requests[1].finish(['b']);
  await refresh;
  requests[0].finish(['a']);
  await flush();
  assert.equal(model.value, 'b');
  assert.deepEqual([...model.options.values], ['b']);
});

test('selection changed while fetching is retained', async () => {
  const { model, requests } = await setup();
  model.value = 'chosen';
  requests[0].finish(['saved', 'chosen']);
  await flush();
  assert.equal(model.value, 'chosen');
});

test('global refresh runs after schema reset and recovers from failures', async () => {
  const { model, requests, extension, node } = await setup();
  requests[0].finish(['saved', 'other']);
  await flush();
  model.options.values = []; // ComfyUI reloadNodeDefs resets options first.
  const failed = extension.refreshComboInNodes();
  requests[1].finish(null, false);
  await failed;
  assert.equal(model.value, 'saved');
  assert.deepEqual([...model.options.values], ['saved', 'other']);
  const retry = node.button.callback();
  requests[2].finish(['new']);
  await retry;
  assert.equal(model.value, 'new');
  assert.equal(node.button.options.serialize, false);
});

test('workflow restoration fetches the restored server and model', async () => {
  const { node, url, model, requests } = await setup();
  url.value = 'restored-server';
  model.value = 'restored-model';
  node.onConfigure();
  assert.equal(requests[1].url, 'restored-server');
  requests[0].finish(['default']);
  requests[1].finish(['other', 'restored-model']);
  await flush();
  assert.equal(model.value, 'restored-model');
});

test('invalid response preserves state; successful empty list clears it', async () => {
  const { node, model, requests } = await setup();
  requests[0].finish({ error: 'bad response' });
  await flush();
  assert.equal(model.value, 'saved');
  const refresh = node.button.callback();
  requests[1].finish([]);
  await refresh;
  assert.equal(model.value, '');
  assert.deepEqual([...model.options.values], []);
});

test('removed nodes ignore pending responses and stop refreshing', async () => {
  const { node, model, requests, extension } = await setup();
  node.onRemoved();
  requests[0].finish(['late']);
  await flush();
  await extension.refreshComboInNodes();
  assert.equal(requests.length, 1);
  assert.equal(model.value, 'saved');
});

test('llama.cpp refresh restores workflow selections and ignores stale replies', async () => {
  const model = combo('model', 'initial.gguf');
  const projector = combo('projector', '(none)');
  const lora = combo('lora', '(none)');
  const { node, requests, extension } = await setup('yaLlamacppGenerate', { widgets: [model, projector, lora] });
  assert.equal(requests[0]?.path, '/yallm/get_llamacpp_models');
  assert.equal(requests[0].method, 'POST');
  model.value = 'restored.gguf';
  projector.value = 'mmproj-restored.gguf';
  lora.value = 'restored-lora.gguf';
  node.onConfigure();
  requests[1].finish({
    models: ['initial.gguf', 'restored.gguf'],
    projectors: ['(none)', 'mmproj-restored.gguf'],
    loras: ['(none)', 'restored-lora.gguf'],
  });
  requests[0].finish({ models: ['outdated.gguf'], projectors: ['(none)'] });
  await flush();
  assert.equal(model.value, 'restored.gguf');
  assert.equal(projector.value, 'mmproj-restored.gguf');
  assert.equal(lora.value, 'restored-lora.gguf');

  model.options.values = ['initial.gguf'];
  projector.options.values = ['(none)'];
  lora.options.values = ['(none)'];
  const failed = extension.refreshComboInNodes();
  requests[2].finish({ models: [], projectors: 'invalid' });
  await failed;
  assert.deepEqual([...model.options.values], ['initial.gguf', 'restored.gguf']);
  assert.deepEqual([...projector.options.values], ['(none)', 'mmproj-restored.gguf']);
  assert.deepEqual([...lora.options.values], ['(none)', 'restored-lora.gguf']);
  assert.equal(model.value, 'restored.gguf');
  assert.equal(projector.value, 'mmproj-restored.gguf');
});

test('Llamacpp Generate groups related widgets and migrates its old positional retention control', async () => {
  const oldOrder = [
    'prompt', 'model', 'seed', 'control_after_generate', 'temperature', 'max_tokens',
    'n_ctx', 'n_gpu_layers', 'unload_model', 'projector', 'thinking', 'keep_reason',
    'format', 'keep_alive', 'draft_tokens',
  ];
  const widgets = [...oldOrder.filter(name => name !== 'keep_alive'), 'lora', 'lora_strength'].map(name => combo(name));
  const { node, nodeData, requests } = await setup('yaLlamacppGenerate', { widgets });
  const grouped = [
    'prompt', 'model', 'projector',
    'seed', 'control_after_generate', 'temperature', 'max_tokens',
    'thinking', 'keep_reason', 'format',
    'n_ctx', 'n_gpu_layers', 'draft_tokens', 'unload_model', 'lora', 'lora_strength',
  ];
  assert.deepEqual([...nodeData.fallbackWidgetsValuesNames], grouped);
  assert.deepEqual(Array.from(node.widgets, widget => widget.name), grouped);
  assert.equal(node.widgets[2], widgets[9]);
  const saved = { seed: 2, projector: 'mmproj.gguf', unload_model: false, keep_alive: -2 };
  node.configure({ widgets_values: oldOrder.map(name => saved[name]) });
  assert.equal(node.configured.widgets_values_named.unload_model, false);
  assert.equal(node.configured.widgets_values_named.projector, 'mmproj.gguf');
  node.configure({ widgets_values: grouped.map(name => name === 'unload_model' ? 12 : saved[name]) });
  assert.equal(node.configured.widgets_values_named.unload_model, true);
  assert.equal(Object.hasOwn(node.configured.widgets_values_named, 'keep_alive'), false);
  const withAdapter = { ...saved, lora: 'adapter.gguf', lora_strength: 1.8 };
  node.configure({ widgets_values: grouped.map(name => withAdapter[name]) });
  assert.equal(node.configured.widgets_values_named.lora, 'adapter.gguf');
  assert.equal(node.configured.widgets_values_named.lora_strength, 1.8);
  requests[0].finish({ models: ['saved'], projectors: ['saved'] });
  await flush();
});

test('captioners, decision and dual round migrate legacy retention settings', async () => {
  for (const nodeId of ['yaLlamacppSEGSCaptioner', 'yaLlamacppSEGSCaptionerV2', 'yaLlamacppDecision', 'yaLlamacppChatDual']) {
    const { node, requests } = await setup(nodeId, { widgets: [combo('model'), combo('projector')] });
    node.configure({ widgets_values_named: { unload_model: true, keep_alive: -2 } });
    assert.equal(node.configured.widgets_values_named.unload_model, true);
    node.configure({ widgets_values_named: { unload_model: false, keep_alive: 60 } });
    assert.equal(node.configured.widgets_values_named.unload_model, true);
    node.configure({ widgets_values_named: { keep: -1 } });
    assert.equal(node.configured.widgets_values_named.unload_model, false);
    assert.equal(Object.hasOwn(node.configured.widgets_values_named, 'keep'), false);
    requests[0].finish({ models: ['saved'], projectors: ['saved'] });
    await flush();
  }
});

test('required projector dropdowns exclude the none option', async () => {
  for (const comfyClass of ['yaLlamacppSEGSCaptioner', 'yaLlamacppSEGSCaptionerV2']) {
    const projector = combo('projector', 'old.gguf');
    const { node, requests } = await setup(comfyClass, {
      required: ['projector'],
      widgets: [combo('model'), projector],
    });
    requests[0].finish({ models: ['model.gguf'], projectors: ['(none)', 'mmproj.gguf'] });
    await flush();
    assert.deepEqual([...projector.options.values], ['mmproj.gguf']);
    assert.equal(projector.value, 'mmproj.gguf');
  }
});

test('both dual-round dropdowns refresh from their backend without replacing valid choices', async () => {
  for (const [comfyClass, path, result] of [
    ['yaLlamacppChatDual', '/yallm/get_llamacpp_models', { models: ['a', 'b'], projectors: [] }],
    ['yaOllamaChatDual', '/yallm/get_ollama_models', ['a', 'b']],
  ]) {
    const model1 = combo('model1', 'b');
    const model2 = combo('model2', 'missing');
    const { node, requests } = await setup(comfyClass, {
      widgets: [model1, model2, { name: 'url', value: 'server-a' }],
    });
    assert.equal(requests[0]?.path, path);
    requests[0].finish(result);
    await flush();
    const llamaCpp = comfyClass === 'yaLlamacppChatDual';
    assert.equal(model1.value, 'b');
    assert.equal(model2.value, llamaCpp ? '(same as model1)' : 'a');
    assert.deepEqual([...model2.options.values], llamaCpp ? ['(same as model1)', 'a', 'b'] : ['a', 'b']);
    model2.value = 'a';
    const refresh = node.button.callback();
    requests[1].finish(result);
    await refresh;
    assert.equal(model2.value, 'a');
  }
});

test('llama.cpp nodes have only the model refresh button', async () => {
  const { node, requests } = await setup('yaLlamacppDecision', { widgets: [combo('model'), combo('projector', '(none)')] });
  requests[0].finish({ models: ['saved'], projectors: ['(none)'] });
  await flush();
  assert.deepEqual(Object.keys(node.buttons), ['Refresh models']);
  assert.equal(node.buttons['Refresh models'].options.serialize, false);
});
