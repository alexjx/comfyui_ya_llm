import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { test } from 'node:test';

const source = fs.readFileSync(new URL('../web/js/yallm.js', import.meta.url), 'utf8').replace(/^import .*;\n/, '');
const flush = () => new Promise(setImmediate);
async function setup() {
  let extension;
  const requests = [];
  vm.runInNewContext(source, {
    app: { registerExtension(value) { extension = value; } },
    console: { debug() {}, error() {} }, queueMicrotask,
    fetch: (path, options) => new Promise(resolve => {
      assert.equal(path, '/yallm/get_ollama_models');
      requests.push({ url: JSON.parse(options.body).url,
        finish(models, ok = true) { resolve({ ok, status: 503, json: async () => models }); } });
    }),
  });
  class Decision {
    addWidget(type, name, value, callback, options) { this.button = { callback, options }; }
  }
  Decision.prototype.comfyClass = 'yaOllamaDecision';
  await extension.beforeRegisterNodeDef(Decision, {}, {});
  const node = new Decision();
  const url = { name: 'url', value: 'server-a' };
  const model = { name: 'model', value: 'saved', options: { values: ['saved'] } };
  node.widgets = [url, model];
  node.onNodeCreated();
  await flush();
  return { node, url, model, requests, extension };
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
