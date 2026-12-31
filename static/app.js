/* 铁锈战争地图生成器 — 前端交互（schema 驱动的多引擎表单） */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  /* 线上分享网关要求每个 API 请求携带 sharecode；从当前页面 URL 提取并自动附加。
     本机直连（无 sharecode）时原样返回，不受影响。 */
  const SHARE_PARAM = (() => {
    const sc = new URLSearchParams(location.search).get('sharecode');
    return sc ? 'sharecode=' + encodeURIComponent(sc) : '';
  })();
  function api(url) {
    return SHARE_PARAM ? url + (url.indexOf('?') >= 0 ? '&' : '?') + SHARE_PARAM : url;
  }

  const form = $('genForm');
  const submitBtn = $('submitBtn');
  const submitLabel = submitBtn.querySelector('span');
  const statusChip = $('statusChip');
  const statusText = statusChip.querySelector('span');
  const emptyState = $('emptyState');
  const progressWrap = $('progressWrap');
  const resultArea = $('resultArea');
  const errorBox = $('errorBox');
  const mapGrid = $('mapGrid');
  const engineSelect = $('engineSelect');
  const engineTypeSelect = $('engineTypeSelect');
  const engineCombo = $('engineCombo');
  const engineDesc = $('engineDesc');
  const paramsContainer = $('paramsContainer');
  const advancedBtn = $('advancedBtn');
  const sheetOverlay = $('sheetOverlay');
  const sheetTitle = $('sheetTitle');
  const advancedFields = $('advancedFields');
  const clusterFields = $('clusterFields');
  const seedFields = $('seedFields');
  const progressBar = $('progressBar');
  const progressPct = $('progressPct');
  const progressText = $('progressText');
  const historyBtn = $('historyBtn');
  const historyOverlay = $('historyOverlay');
  const historyList = $('historyList');
  const historyLimit = $('historyLimit');
  const historyLimitVal = $('historyLimitVal');
  const historyTicks = $('historyTicks');
  const historySave = $('historySave');
  const histLimitField = $('histLimitField');

  let engines = [];
  let engineTypes = [];
  let engineMap = {};
  let currentEngine = null;
  let ttlTimer = null;
  let siteConfig = {};
  let siteByEngine = {};
  let siteText = {};
  let siteTTLMinutes = 10;
  let histLimits = [20, 30, 40, 50, 60, 70, 80, 90, 100];
  let histDefLimit = 20;
  let histDefSave = true;
  let histReady = false;

  /* 文案与界面配置由后端下发的 site_config.json 提供，改配置即改显示，前端不写死。
     引擎可覆盖 text/history/ttl，切换引擎时按 siteByEngine 重新应用。 */
  function txt(key, fallback) {
    return siteText[key] !== undefined ? siteText[key] : fallback;
  }

  function applySiteText(site, ttlMinutes) {
    const s = site || {};
    siteText = s.text || {};
    siteTTLMinutes = ttlMinutes !== undefined ? ttlMinutes :
      (s.ttl && s.ttl.minutes) || 10;
    histLimits = [20, 30, 40, 50, 60, 70, 80, 90, 100];
    histDefLimit = 20;
    histDefSave = true;
    const h = s.history || {};
    if (Array.isArray(h.limits) && h.limits.length) histLimits = h.limits.slice();
    if (histLimits.indexOf(Number(h.default_limit)) >= 0) histDefLimit = Number(h.default_limit);
    else if (histLimits.indexOf(histDefLimit) < 0) histDefLimit = histLimits[0];
    if (typeof h.default_save === 'boolean') histDefSave = h.default_save;

    if (siteText.page_title) document.title = siteText.page_title;
    document.querySelectorAll('[data-text]').forEach((node) => {
      const v = txt(node.getAttribute('data-text'), null);
      if (v === null) return;
      node.textContent = node.getAttribute('data-text') === 'ttl_note'
        ? String(v).replace('{n}', String(siteTTLMinutes)) : String(v);
    });
    document.querySelectorAll('[data-text-list]').forEach((node) => {
      const arr = siteText[node.getAttribute('data-text-list')];
      if (!Array.isArray(arr)) return;
      const items = node.querySelectorAll('li');
      arr.forEach((v, i) => {
        let li = items[i];
        if (!li) { li = el('li'); li.appendChild(el('b')); node.appendChild(li); }
        const b = li.querySelector('b');
        if (b) b.textContent = String(v); else li.textContent = String(v);
      });
      for (let i = arr.length; i < items.length; i++) node.removeChild(items[i]);
    });
    if (histReady) syncHistLimitUI();
  }

  function applyEngineSite(id) {
    const cfg = siteByEngine[id] || siteConfig;
    applySiteText(cfg, cfg.ttl && cfg.ttl.minutes !== undefined ? cfg.ttl.minutes : siteTTLMinutes);
  }

  /* ── 工具 ─────────────────────────────── */

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  /* 清空子节点：不用 replaceChildren（较旧内核不支持） */
  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function field(labelText, helpText) {
    const wrap = el('label', 'field');
    wrap.appendChild(el('span', 'lbl', labelText));
    if (helpText) wrap.appendChild(el('span', 'help', helpText));
    return wrap;
  }

  function icon(id, cls) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', cls || 'i');
    svg.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    use.setAttribute('href', '#' + id);
    use.setAttributeNS('http://www.w3.org/1999/xlink', 'xlink:href', '#' + id);
    svg.appendChild(use);
    return svg;
  }

  const SEED_ALNUM = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';

  function randomSeed(opts) {
    opts = opts || {};
    if (opts.alphabet === 'alnum') {
      const n = opts.length || 10;
      const bytes = new Uint8Array(n);
      crypto.getRandomValues(bytes);
      let out = '';
      for (let i = 0; i < n; i++) out += SEED_ALNUM[bytes[i] % SEED_ALNUM.length];
      return out;
    }
    const buf = new Uint32Array(2);
    crypto.getRandomValues(buf);
    if (typeof BigInt === 'function') {
      return ((BigInt(buf[0]) << BigInt(32)) | BigInt(buf[1])).toString();
    }
    return String(buf[0]) + String(buf[1]).padStart(10, '0');
  }

  function paintRange(input) {
    const min = parseFloat(input.min);
    const max = parseFloat(input.max);
    const v = parseFloat(input.value);
    const p = ((v - min) / (max - min)) * 100;
    input.style.setProperty('--p', p.toFixed(1) + '%');
  }

  /* ── 自定义下拉：统一 UI，替代浏览器原生 select 弹窗 ──────────
     接受一个真实的 <select>（承载值 / 参与 FormData / 无障碍语义），
     在其位置渲染自定义触发器 + 选项列表；选中时同步 native.value 并派发
     change 事件，保持与原有表单逻辑（applyVisibility、提交）完全兼容。 */
  let openMenu = null;

  function closeMenus() {
    document.querySelectorAll('.combo.is-open').forEach((c) => {
      c.classList.remove('is-open');
      const tr = c.querySelector('.combo-trigger');
      if (tr) tr.setAttribute('aria-expanded', 'false');
      const mn = c.querySelector('.combo-menu');
      if (mn) mn.hidden = true;
    });
    openMenu = null;
  }

  function makeCombo(native) {
    let options = [];
    const root = el('div', 'combo');
    const trigger = el('button', 'combo-trigger');
    trigger.type = 'button';
    trigger.setAttribute('aria-haspopup', 'listbox');
    trigger.setAttribute('aria-expanded', 'false');
    const cur = el('span', 'combo-value');
    trigger.appendChild(cur);
    trigger.appendChild(icon('i-chevron', 'i combo-caret'));
    const menu = el('div', 'combo-menu');
    menu.setAttribute('role', 'listbox');
    menu.hidden = true;

    function readOptions() {
      return Array.from(native.options).map((o) => ({ value: o.value, label: o.textContent }));
    }
    function labelOf(v) {
      const hit = options.find((o) => o.value === String(v));
      return hit ? hit.label : '';
    }
    function paint() {
      cur.textContent = labelOf(native.value);
      menu.querySelectorAll('.combo-opt').forEach((node) => {
        const on = node.dataset.value === String(native.value);
        node.classList.toggle('is-sel', on);
        node.setAttribute('aria-selected', on ? 'true' : 'false');
      });
    }
    function choose(v) {
      native.value = v;
      paint();
      closeMenus();
      trigger.focus();
      native.dispatchEvent(new Event('input', { bubbles: true }));
      native.dispatchEvent(new Event('change', { bubbles: true }));
    }
    function open() {
      closeMenus();
      root.classList.add('is-open');
      trigger.setAttribute('aria-expanded', 'true');
      menu.hidden = false;
      openMenu = menu;
      const sel = menu.querySelector('.combo-opt.is-sel') || menu.querySelector('.combo-opt');
      if (sel) sel.scrollIntoView({ block: 'nearest' });
    }
    function close() {
      root.classList.remove('is-open');
      trigger.setAttribute('aria-expanded', 'false');
      menu.hidden = true;
      if (openMenu === menu) openMenu = null;
    }
    /* 供外部/父级切换时统一收起 */
    root._closeCombo = close;

    function rebuild() {
      options = readOptions();
      clearNode(menu);
      options.forEach((o) => {
        const item = el('div', 'combo-opt', o.label);
        item.setAttribute('role', 'option');
        item.dataset.value = o.value;
        item.tabIndex = 0;
        item.addEventListener('click', () => choose(o.value));
        item.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose(o.value); }
        });
        menu.appendChild(item);
      });
      paint();
    }
    /* 原生 select 的选项变化后，由外部调用刷新下拉项与显示 */
    native._comboRebuild = rebuild;

    trigger.addEventListener('click', () => {
      if (menu.hidden) open(); else close();
    });
    trigger.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        if (menu.hidden) open();
        const items = Array.from(menu.querySelectorAll('.combo-opt'));
        const i = items.indexOf(document.activeElement);
        const next = e.key === 'ArrowDown'
          ? Math.min(items.length - 1, i + 1)
          : Math.max(0, i < 0 ? items.length - 1 : i - 1);
        if (items[next]) items[next].focus();
      } else if (e.key === 'Escape') {
        close(); trigger.focus();
      }
    });
    menu.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { e.preventDefault(); close(); trigger.focus(); }
      else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        const items = Array.from(menu.querySelectorAll('.combo-opt'));
        const i = items.indexOf(document.activeElement);
        const next = e.key === 'ArrowDown'
          ? Math.min(items.length - 1, i + 1)
          : Math.max(0, i - 1);
        if (items[next]) items[next].focus();
      }
    });

    native.addEventListener('input', paint);
    native.addEventListener('change', paint);
    native.classList.add('combo-native');
    native.parentNode.insertBefore(root, native);
    native.style.display = 'none';
    root.appendChild(trigger);
    root.appendChild(native);
    root.appendChild(menu);
    rebuild();
    return root;
  }

  document.addEventListener('click', (e) => {
    if (openMenu && !openMenu.closest('.combo').contains(e.target)) closeMenus();
  });

  /* ── 表单渲染：按 manifest 的 widget 类型生成控件 ─────────── */

  function renderWidget(p) {
    const key = p.key;
    switch (p.widget) {
      case 'text': {
        const wrap = field(p.label, null);
        const row = el('span', 'input-row');
        const input = el('input');
        input.type = 'text'; input.name = key; input.value = p.default != null ? p.default : '';
        if (p.placeholder) input.placeholder = p.placeholder;
        row.appendChild(input);
        if (p.random) {
          const b = el('button', 'rnd rnd-lg', '');
          b.type = 'button'; b.dataset.rand = key;
          b.title = '随机'; b.setAttribute('aria-label', '随机' + p.label);
          b.appendChild(icon('i-dice'));
          row.appendChild(b);
        }
        wrap.insertBefore(row, wrap.querySelector('.help'));
        if (p.help) wrap.appendChild(el('span', 'help', p.help));
        return wrap;
      }
      case 'number': {
        const wrap = field(p.label, p.help);
        const input = el('input');
        input.type = 'number'; input.name = key; input.value = p.default != null ? p.default : 0;
        if (p.min !== undefined) input.min = p.min;
        if (p.max !== undefined) input.max = p.max;
        input.inputMode = 'numeric';
        wrap.insertBefore(input, wrap.querySelector('.help'));
        return wrap;
      }
      case 'select': {
        /* 不能用 <label> 包裹：label 会把内部点击转发给第一个按钮（触发按钮），
           导致选中选项收起后又被补发的点击重新展开。 */
        const wrap = el('div', 'field');
        wrap.appendChild(el('span', 'lbl', p.label));
        if (p.help) wrap.appendChild(el('span', 'help', p.help));
        const sel = el('select');
        sel.name = key;
        (p.options || []).forEach((o) => {
          const opt = el('option', null, o.label);
          opt.value = o.value;
          if (String(o.value) === String(p.default)) opt.selected = true;
          sel.appendChild(opt);
        });
        const anchor = wrap.querySelector('.help');
        if (anchor) wrap.insertBefore(sel, anchor); else wrap.appendChild(sel);
        makeCombo(sel);
        return wrap;
      }
      case 'seg': {
        const opts = p.options || [];
        // 连续整数选项（如玩家数 2~10）用滑块更直观；离散选项（资源争夺点
        // 0/2/3）保留分段按钮。这样所有引擎共用一套前端，不必改归档 manifest。
        const vals = opts.map((o) => Number(o.value));
        const dense = vals.length >= 5 && vals.every((v, i) =>
          Number.isInteger(v) && (i === 0 || v === vals[i - 1] + 1));
        if (dense) {
          const wrap = el('label', 'field');
          const lblRow = el('span', 'lbl-row');
          lblRow.appendChild(el('span', 'lbl', p.label));
          const tools = el('span', 'val-tools');
          const out = el('output', 'val mono', String(p.default));
          out.dataset.outFor = key;
          tools.appendChild(out);
          lblRow.appendChild(tools);
          wrap.appendChild(lblRow);
          const input = el('input');
          input.type = 'range'; input.name = key;
          input.min = vals[0]; input.max = vals[vals.length - 1]; input.step = 1;
          input.value = p.default;
          wrap.appendChild(input);
          if (p.help) wrap.appendChild(el('span', 'help', p.help));
          bindRange(p, input, out);
          return wrap;
        }
        const wrap = el('div', 'field');
        wrap.appendChild(el('span', 'lbl', p.label));
        const seg = el('div', 'seg');
        seg.setAttribute('role', 'radiogroup');
        seg.setAttribute('aria-label', p.label);
        (p.options || []).forEach((o) => {
          const lab = el('label');
          const input = el('input');
          input.type = 'radio'; input.name = key; input.value = o.value;
          if (String(o.value) === String(p.default)) input.checked = true;
          lab.appendChild(input);
          lab.appendChild(el('span', null, o.label));
          seg.appendChild(lab);
        });
        wrap.appendChild(seg);
        if (p.help) wrap.appendChild(el('span', 'help', p.help));
        return wrap;
      }
      case 'optlist': {
        const wrap = el('div', 'field');
        wrap.appendChild(el('span', 'lbl', p.label));
        const list = el('div', 'opt-list');
        list.setAttribute('role', 'radiogroup');
        (p.options || []).forEach((o) => {
          const lab = el('label', 'opt');
          const input = el('input');
          input.type = 'radio'; input.name = key; input.value = o.value;
          if (String(o.value) === String(p.default)) { input.checked = true; lab.classList.add('is-checked'); }
          lab.appendChild(input);
          const txt = el('span', 'opt-text');
          txt.appendChild(el('b', null, o.label));
          if (o.desc) txt.appendChild(el('em', null, o.desc));
          lab.appendChild(txt);
          list.appendChild(lab);
        });
        list.addEventListener('change', () => {
          list.querySelectorAll('.opt').forEach((lab) => {
            const inp = lab.querySelector('input');
            if (inp) lab.classList.toggle('is-checked', !!inp.checked);
          });
        });
        wrap.appendChild(list);
        return wrap;
      }
      case 'range': {
        const wrap = el('label', 'field');
        const lblRow = el('span', 'lbl-row');
        lblRow.appendChild(el('span', 'lbl', p.label));
        const tools = el('span', 'val-tools');
        const out = el('output', 'val mono', displayValue(p, p.default));
        out.dataset.outFor = key;
        tools.appendChild(out);
        if (p.random) {
          const b = el('button', 'rnd', '');
          b.type = 'button'; b.dataset.rand = key;
          b.title = '随机' + p.label; b.setAttribute('aria-label', '随机' + p.label);
          b.appendChild(icon('i-dice'));
          tools.appendChild(b);
        }
        lblRow.appendChild(tools);
        wrap.appendChild(lblRow);
        const input = el('input');
        input.type = 'range'; input.name = key;
        input.min = p.min; input.max = p.max; input.step = p.step;
        input.value = p.default;
        wrap.appendChild(input);
        if (p.help) wrap.appendChild(el('span', 'help', p.help));
        bindRange(p, input, out);
        return wrap;
      }
      case 'switch': {
        const wrap = el('label', 'switch-row');
        const txt = el('span', 'switch-text');
        txt.appendChild(el('b', null, p.label));
        if (p.help) txt.appendChild(el('em', null, p.help));
        wrap.appendChild(txt);
        const input = el('input');
        input.type = 'checkbox'; input.name = key; input.value = 'true';
        input.checked = !!p.default; input.className = 'switch';
        wrap.appendChild(input);
        return wrap;
      }
      case 'popup': {
        // 开关 + 设置入口：关闭时提交 off_value（默认 0），打开时显示通栏设置按钮；
        // 点按钮弹出独立浮层，内含数量档位与 panel=cluster 的参数。
        const offValue = p.off_value !== undefined ? p.off_value : 0;
        const enabled = Number(p.default) !== Number(offValue);
        const wrap = el('div', 'fold');
        wrap.dataset.fold = key;

        const head = el('label', 'fold-head');
        const txt = el('span', 'switch-text');
        txt.appendChild(el('b', null, p.label));
        head.appendChild(txt);
        const toggle = el('input');
        toggle.type = 'checkbox'; toggle.className = 'switch fold-toggle';
        toggle.checked = enabled;
        toggle.setAttribute('aria-label', p.label);
        head.appendChild(toggle);
        wrap.appendChild(head);

        const entry = el('div', 'popup-entry');
        entry.hidden = !enabled;
        const btn = el('button', 'btn btn-ghost btn-sm btn-block');
        btn.type = 'button';
        btn.appendChild(icon('i-sliders'));
        btn.appendChild(el('span', null, '设置'));
        btn.addEventListener('click', (e) => {
          e.preventDefault();
          openSheet(p.popup_title || (p.label + '设置'), clusterFields);
        });
        entry.appendChild(btn);
        wrap.appendChild(entry);

        // 数量档位放进设置浮层（过滤掉 off_value「无」）
        const choices = (p.options || []).filter(
          (o) => Number(o.value) !== Number(offValue));
        const seg = el('div', 'seg');
        seg.setAttribute('role', 'radiogroup');
        seg.setAttribute('aria-label', p.label + '数量');
        let defSet = false;
        choices.forEach((o) => {
          const lab = el('label');
          const input = el('input');
          input.type = 'radio'; input.name = key + '__pn'; input.value = o.value;
          if (!defSet && String(o.value) === String(p.default)) {
            input.checked = true; defSet = true;
          }
          lab.appendChild(input);
          lab.appendChild(el('span', null, o.label));
          seg.appendChild(lab);
        });
        if (!defSet && choices.length) seg.querySelector('input').checked = true;
        clusterFields.insertBefore(seg, clusterFields.firstChild);

        const hidden = el('input');
        hidden.type = 'hidden'; hidden.name = key;
        wrap.appendChild(hidden);

        const sync = () => {
          entry.hidden = !toggle.checked;
          wrap.classList.toggle('is-open', toggle.checked);
          const picked = seg.querySelector('input:checked');
          hidden.value = toggle.checked
            ? (picked ? picked.value : (choices[0] || {}).value || String(offValue))
            : String(offValue);
        };
        toggle.addEventListener('change', sync);
        seg.addEventListener('change', sync);
        sync();
        return wrap;
      }
      case 'batchrand': {
        // 一键随机：一个按钮同时随机 targets 列出的多个参数
        const wrap = el('div', 'field');
        const btn = el('button', 'btn btn-ghost btn-block rand-batch');
        btn.type = 'button';
        btn.appendChild(icon('i-dice'));
        btn.appendChild(el('span', null, p.label));
        btn.addEventListener('click', (e) => {
          e.preventDefault();
          (p.targets || []).forEach((k) => randomizeOne(k));
        });
        wrap.appendChild(btn);
        if (p.help) wrap.appendChild(el('span', 'help', p.help));
        return wrap;
      }
      case 'seed_settings': {
        // 不单独占一行：由 attachSeedSettings 挂到种子输入框旁的小设置按钮
        return null;
      }
      default:
        return null;
    }
  }

  function displayValue(p, v) {
    if (p.display_map && p.display_map[String(v)] !== undefined) {
      return p.display_map[String(v)];
    }
    if (p.display === 'percent') return Math.round(Number(v) * 100) + '%';
    const dec = p.decimals;
    return dec !== undefined ? Number(v).toFixed(dec) : String(v);
  }

  function bindRange(p, input, out) {
    const paint = () => {
      paintRange(input);
      out.textContent = displayValue(p, input.value);
    };
    input.addEventListener('input', paint);
    paint();
  }

  /* ── 渲染整个表单 ─────────────────────────── */

  function renderForm(engine) {
    closeMenus();
    closeSheet();
    clearNode(paramsContainer);
    clearNode(advancedFields);
    clearNode(clusterFields);
    clearNode(seedFields);
    const groups = [];
    const gindex = {};
    let hasAdvanced = false;
    (engine.params || []).forEach((p) => {
      const widget = renderWidget(p);
      if (!widget) return;
      widget.dataset.key = p.key;
      if (p.visible_when) widget.dataset.visibleWhen = JSON.stringify(p.visible_when);
      // 声明 panel 的参数收进对应独立浮层，不平铺在主表单里
      if (p.panel === 'advanced') {
        hasAdvanced = true;
        advancedFields.appendChild(widget);
        return;
      }
      if (p.panel === 'cluster') {
        clusterFields.appendChild(widget);
        return;
      }
      const g = p.group || '其他';
      if (!(g in gindex)) {
        gindex[g] = el('div', 'group');
        const head = el('div', 'group-head');
        head.appendChild(el('span', null, g));
        gindex[g].appendChild(head);
        groups.push(gindex[g]);
      }
      gindex[g].appendChild(widget);
    });
    groups.forEach((g) => paramsContainer.appendChild(g));
    advancedBtn.hidden = !hasAdvanced;
    paramsContainer.setAttribute('aria-busy', 'false');
    attachSeedSettings(engine);
    bindRandomButtons();
    applyVisibility();
  }

  /* 种子处理方式：配置驱动的小设置按钮，挂在种子输入框旁，不占独立表单行。
     默认值/选项全来自 manifest；归档版未声明该参数就不渲染也不提交。 */
  /* ── 声明式约束文案与校验（与后端共用 manifest.constraints）────── */

  function formatConstraintText(text, then, value, count) {
    return String(text || '').replace(/\{([a-z_]+)\}/g, (_, k) => {
      const v = k === 'value' ? value : (k === 'count' ? count : (then || {})[k]);
      return v === undefined ? '{' + k + '}' : String(v);
    });
  }

  function validateConstraints(engine, values) {
    const list = (engine && engine.constraints) || [];
    for (const c of list) {
      if (String(values[c.when.key]) !== String(c.when.equals)) continue;
      const then = c.then || {};
      const field = then.field;
      const raw = String(values[field] == null ? '' : values[field]).trim();
      const count = parseInt(values[then.count_field || 'count'], 10) || 1;
      const problems = [];
      const rx = then.pattern ? new RegExp(then.pattern) : null;
      if (rx && !rx.test(raw)) {
        problems.push('pattern');
      } else if (then.min !== undefined || then.max !== undefined) {
        const n = Number(raw);
        if (!Number.isSafeInteger(n) ||
            (then.min !== undefined && n < then.min) ||
            (then.max !== undefined && n > then.max)) problems.push('range');
      }
      if (!problems.length && then.batch_max !== undefined) {
        const n = Number(raw);
        if (!Number.isSafeInteger(n) || n + Math.max(0, count - 1) > then.batch_max) {
          problems.push('batch');
        }
      }
      if (problems.length) {
        const tpl = (then.messages || {})[problems[0]] || then.message ||
          '参数「' + field + '」不满足约束';
        return formatConstraintText(tpl, then, values[field], count);
      }
    }
    return null;
  }

  function attachSeedSettings(engine) {
    const p = (engine.params || []).find((x) => x.widget === 'seed_settings');
    if (!p) return;
    const seedInput = form.querySelector('[name="' + (p.attach_to || 'seed') + '"]');
    if (!seedInput) return;
    const row = seedInput.parentNode;
    const decl = (engine.constraints || []).find(
      (c) => c.then && c.then.field === (p.attach_to || 'seed'));
    const then = decl ? decl.then : {};

    const hidden = el('input');
    hidden.type = 'hidden'; hidden.name = p.key; hidden.value = p.default;

    const btn = el('button', 'rnd rnd-lg seed-cfg');
    btn.type = 'button';
    btn.title = p.popup_title || '种子设置';
    btn.setAttribute('aria-label', btn.title);
    btn.appendChild(icon('i-gear'));
    const syncBtn = () => btn.classList.toggle('is-custom', hidden.value !== p.default);
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      openSheet(p.popup_title || '种子设置', seedFields);
    });

    const list = el('div', 'opt-list');
    list.setAttribute('role', 'radiogroup');
    list.setAttribute('aria-label', p.label);
    (p.options || []).forEach((o) => {
      const lab = el('label', 'opt');
      const input = el('input');
      input.type = 'radio'; input.name = p.key + '__pn'; input.value = o.value;
      input.checked = String(o.value) === String(p.default);
      lab.appendChild(input);
      const txt = el('span', 'opt-text');
      txt.appendChild(el('b', null, o.label));
      if (o.desc) txt.appendChild(el('em', null, formatConstraintText(o.desc, then)));
      lab.appendChild(txt);
      list.appendChild(lab);
    });
    list.addEventListener('change', () => {
      const picked = list.querySelector('input:checked');
      hidden.value = picked ? picked.value : String(p.default);
      syncBtn();
    });
    hidden.addEventListener('change', () => {
      const hit = list.querySelector('input[value="' + hidden.value + '"]');
      if (hit) hit.checked = true;
      syncBtn();
    });

    if (p.popup_note) {
      seedFields.appendChild(el('p', 'seed-cfg-note',
        formatConstraintText(p.popup_note, then)));
    }
    seedFields.appendChild(list);
    row.insertBefore(btn, seedInput.nextSibling);
    form.appendChild(hidden);
    syncBtn();
  }

  /* ── 随机按钮 ─────────────────────────── */

  /* 随机单个参数：按 manifest 的 random 声明取值并写回控件。
     单个骰子按钮与「一键随机地形」批量按钮共用此逻辑。 */
  function randomizeOne(key) {
    const p = (currentEngine.params || []).find((x) => x.key === key);
    if (!p || !p.random) return;
    const r = p.random;
    if (r.mode === 'seed') {
      const input = form.querySelector('[name="' + key + '"]');
      if (!input) return;
      input.value = randomSeed(r);
      input.dispatchEvent(new Event('input', { bubbles: true }));
    } else if (r.mode === 'range') {
      const steps = Math.round((r.max - r.min) / r.step);
      const v = (r.min + Math.floor(Math.random() * (steps + 1)) * r.step).toFixed(2);
      setInput(key, v);
    } else if (r.mode === 'choice') {
      const picks = r.values;
      setInput(key, String(picks[Math.floor(Math.random() * picks.length)]));
    }
  }

  function bindRandomButtons() {
    form.querySelectorAll('[data-rand]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        randomizeOne(btn.dataset.rand);
      });
    });
  }

  function setInput(key, value) {
    const input = form.querySelector('[name="' + key + '"]');
    if (!input) return;
    input.value = value;
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }

  /* ── 条件显示（visible_when）───────────────────── */

  function applyVisibility() {
    form.querySelectorAll('[data-visible-when]').forEach((node) => {
      const cond = JSON.parse(node.dataset.visibleWhen);
      const ctrl = form.querySelector('[name="' + cond.key + '"]');
      const val = ctrl ? (ctrl.value) : null;
      node.hidden = String(val) !== String(cond.equals);
    });
  }

  /* ── 独立设置浮层 ──────────────────────── */

  function openSheet(title, host) {
    closeMenus();
    if (!historyOverlay.hidden) closeHistory();
    sheetTitle.textContent = title;
    advancedFields.hidden = host !== advancedFields;
    clusterFields.hidden = host !== clusterFields;
    seedFields.hidden = host !== seedFields;
    sheetOverlay.hidden = false;
    advancedBtn.setAttribute('aria-expanded', host === advancedFields ? 'true' : 'false');
  }

  function closeSheet() {
    if (!sheetOverlay) return;
    sheetOverlay.hidden = true;
    advancedBtn.setAttribute('aria-expanded', 'false');
  }

  advancedBtn.addEventListener('click', () => {
    if (advancedBtn.hidden) return;
    if (sheetOverlay.hidden) openSheet('高级选项', advancedFields); else closeSheet();
  });
  sheetOverlay.addEventListener('click', (e) => {
    if (e.target.closest('[data-sheet-close]')) closeSheet();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (!sheetOverlay.hidden) closeSheet();
      if (!historyOverlay.hidden) closeHistory();
    }
  });

  /* ── 引擎选择：类型 + 版本联动 ───────────── */

  function selectEngine(id) {
    currentEngine = engineMap[id] || engines[0];
    applyEngineSite(currentEngine.id);
    engineDesc.textContent = currentEngine.channel === 'testing'
      ? (currentEngine.description || txt('testing_note', '测试版，可能不稳定')) : (currentEngine.description || '');
    engineDesc.classList.toggle('is-testing', currentEngine.channel === 'testing');
    renderForm(currentEngine);
    applyVisibility();
  }

  function enginesOfType(typeId) {
    return engines.filter((e) => e.type === typeId);
  }

  /* 版本下拉只列当前类型下的版本号；选项变化后刷新自定义下拉 */
  function fillVersionOptions(typeId, pickId) {
    const list = enginesOfType(typeId);
    clearNode(engineSelect);
    list.forEach((e) => {
      const opt = el('option', null, e.version);
      opt.value = e.id;
      engineSelect.appendChild(opt);
    });
    const hit = list.find((e) => e.id === pickId);
    engineSelect.value = hit ? hit.id : (list[0] ? list[0].id : '');
    if (engineSelect._comboRebuild) engineSelect._comboRebuild();
  }

  /* 按引擎 id 同步类型 / 版本两个下拉并切到该引擎（历史导入等场景） */
  function activateEngine(id) {
    const e = engineMap[id];
    if (!e) return false;
    if (engineTypeSelect.value !== e.type) {
      engineTypeSelect.value = e.type;
      if (engineTypeSelect._comboRebuild) engineTypeSelect._comboRebuild();
      fillVersionOptions(e.type, id);
      selectEngine(id);
    } else if (engineSelect.value !== id) {
      engineSelect.value = id;
      if (engineSelect._comboRebuild) engineSelect._comboRebuild();
      engineSelect.dispatchEvent(new Event('change', { bubbles: true }));
    }
    return true;
  }

  form.addEventListener('input', applyVisibility);
  form.addEventListener('change', applyVisibility);

  /* ── 初始化：拉取引擎列表 ────────────────────── */

  async function init() {
    try {
      const resp = await fetch(api('/api/engines'));
      const data = await resp.json();
      siteConfig = data.site || {};
      siteByEngine = data.site_by_engine || {};
      applySiteText(siteConfig, data.ttl_minutes);
      initHistory();
      engines = data.engines || [];
      engineTypes = data.engine_types || [];
      engineMap = {};
      engines.forEach((e) => { engineMap[e.id] = e; });

      const defaultHit = engines.find((e) => e.type === data.default_type
        && e.version === data.default_version && e.channel === 'stable')
        || (data.default && engineMap[data.default] ? engineMap[data.default] : null)
        || engines[0];

      clearNode(engineTypeSelect);
      engineTypes.forEach((t) => {
        const opt = el('option', null, t.name);
        opt.value = t.id;
        engineTypeSelect.appendChild(opt);
      });
      makeCombo(engineTypeSelect);
      engineTypeSelect.addEventListener('change', () => {
        const typeId = engineTypeSelect.value;
        const list = enginesOfType(typeId);
        const defId = defaultHit && defaultHit.type === typeId ? defaultHit.id : null;
        const pick = defId || (list[0] && list[0].id);
        fillVersionOptions(typeId, pick);
        if (pick) selectEngine(pick);
      });

      makeCombo(engineSelect);
      engineSelect.addEventListener('change', () => selectEngine(engineSelect.value));

      if (defaultHit) {
        engineTypeSelect.value = defaultHit.type;
        if (engineTypeSelect._comboRebuild) engineTypeSelect._comboRebuild();
        fillVersionOptions(defaultHit.type, defaultHit.id);
        selectEngine(defaultHit.id);
      }
    } catch (err) {
      applySiteText({});
      initHistory();
      engineDesc.textContent = '引擎加载失败：' + err.message;
      errorBox.textContent = '无法加载引擎列表：' + err.message;
      errorBox.hidden = false;
    }
  }

  /* ── 状态 ─────────────────────────────── */

  function setState(text, state) {
    statusText.textContent = text;
    statusChip.dataset.state = state;
  }

  function setBusy(busy) {
    submitBtn.disabled = busy;
    submitLabel.textContent = busy ? '生成中…' : txt('submit_btn', '开始生成');
  }

  function showError(msg) {
    errorBox.textContent = '生成失败：' + msg;
    errorBox.hidden = false;
    setState('失败', 'error');
    setBusy(false);
  }

  /* ── 下载倒计时 ───────────────────────── */

  function startTtl(seconds) {
    const box = $('ttlBox');
    const text = $('ttlText');
    if (ttlTimer) { clearInterval(ttlTimer); ttlTimer = null; }
    if (seconds === null || seconds === undefined) { box.hidden = true; return; }
    let left = Math.max(0, parseInt(seconds, 10) || 0);
    box.hidden = false;
    const disableDownloads = () => {
      document.querySelectorAll('.btn-map, .btn-cover, #downloadBtn').forEach((a) => {
        a.classList.add('is-disabled');
        a.removeAttribute('href');
      });
    };
    const render = () => {
      if (left <= 0) {
        box.classList.add('expired');
        text.textContent = '下载时间已到，服务器已删除这批文件，请重新生成。';
        disableDownloads();
        clearInterval(ttlTimer); ttlTimer = null;
        return;
      }
      box.classList.remove('expired');
      const mm = Math.floor(left / 60);
      const ss = left % 60;
      text.textContent = '下载窗口剩余 ' +
        (mm > 0 ? mm + ' 分 ' : '') + String(ss).padStart(2, '0') + ' 秒，到期自动删除';
      left -= 1;
    };
    render();
    ttlTimer = setInterval(render, 1000);
  }

  /* ── 生成历史（纯本地，只存参数，不存地图） ─────────── */

  const HIST_KEY = 'rw_gen_history_v1';
  const HIST_LIMIT_KEY = 'rw_gen_history_limit_v1';
  const HIST_ENABLED_KEY = 'rw_gen_history_enabled_v1';
  let histRecords = [];
  let histLimit = histDefLimit;
  let histEnabled = histDefSave;

  function histRead() {
    try {
      const raw = localStorage.getItem(HIST_KEY);
      const arr = raw ? JSON.parse(raw) : [];
      histRecords = Array.isArray(arr) ? arr : [];
    } catch (e) { histRecords = []; }
    try {
      const n = parseInt(localStorage.getItem(HIST_LIMIT_KEY), 10);
      histLimit = histLimits.indexOf(n) >= 0 ? n : histDefLimit;
    } catch (e) { histLimit = histDefLimit; }
    try {
      const v = localStorage.getItem(HIST_ENABLED_KEY);
      histEnabled = v === null ? histDefSave : v !== '0';
    } catch (e) { histEnabled = histDefSave; }
  }

  function histSave() {
    try {
      localStorage.setItem(HIST_KEY, JSON.stringify(histRecords));
      localStorage.setItem(HIST_LIMIT_KEY, String(histLimit));
    } catch (e) { /* 隐私模式或容量不足时静默降级 */ }
  }

  /* 只丢弃超出上限的最旧部分，其余原样保留 */
  function histTrim() {
    if (histRecords.length > histLimit) histRecords.length = histLimit;
  }

  function histAdd(engineId, fd) {
    if (!histEnabled) return;
    const params = {};
    fd.forEach((v, k) => {
      if (k.indexOf('__') >= 0) return;   // 跳过浮层内部控件（如 cluster__pn）
      params[k] = String(v);
    });
    histRecords.unshift({ at: Date.now(), engine: engineId, params });
    histTrim();
    histSave();
  }

  function histFormatTime(ts) {
    const d = new Date(ts);
    const pad = (n) => String(n).padStart(2, '0');
    return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()) +
      ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes());
  }

  function histParamDisplay(p, v) {
    if (!p) return v;
    if (p.widget === 'switch') return v === 'true' || v === true ? '开' : '关';
    if (p.options) {
      const hit = p.options.find((o) => String(o.value) === String(v));
      if (hit) return hit.label;
    }
    return displayValue(p, v);
  }

  function histRender() {
    closeMenus();
    clearNode(historyList);
    const count = el('p', 'hist-count', '已保存 ' + histRecords.length + ' / ' + histLimit + ' 条');
    historyList.appendChild(count);
    if (!histRecords.length) {
      historyList.appendChild(el('div', 'hist-empty', histEnabled ? txt('hist_empty', '还没有生成记录') : txt('hist_off', '已关闭历史保存')));
      return;
    }
    histRecords.forEach((rec) => {
      const eng = engineMap[rec.engine];
      const engName = eng ? eng.name : rec.engine;
      const params = rec.params || {};
      const item = el('details', 'hist-item');
      const sum = el('summary');
      sum.appendChild(el('span', 'hist-time', histFormatTime(rec.at)));
      const main = el('span', 'hist-main');
      main.appendChild(el('span', 'hist-eng', engName));
      main.appendChild(el('span', 'hist-seed', '种子 ' + (params.seed || '—')));
      sum.appendChild(main);
      sum.appendChild(icon('i-chevron', 'i'));
      item.appendChild(sum);
      const dl = el('dl', 'hist-dl');
      (eng ? (eng.params || []) : []).forEach((p) => {
        if (params[p.key] === undefined) return;
        dl.appendChild(el('dt', null, p.label));
        dl.appendChild(el('dd', null, histParamDisplay(p, params[p.key])));
      });
      item.appendChild(dl);
      const imp = el('button', 'btn btn-ghost btn-sm hist-import');
      imp.type = 'button';
      imp.appendChild(icon('i-arrow'));
      imp.appendChild(el('span', null, txt('hist_import', '导入参数')));
      imp.addEventListener('click', () => histImport(rec));
      item.appendChild(imp);
      historyList.appendChild(item);
    });
  }

  /* 把历史记录的参数一键填回当前表单 */
  function histImport(rec) {
    const eng = engineMap[rec.engine];
    if (!eng) return;
    closeHistory();
    activateEngine(rec.engine);
    const params = rec.params || {};
    (eng.params || []).forEach((p) => {
      const v = params[p.key];
      if (v === undefined) return;
      if (p.widget === 'switch') {
        const cb = form.querySelector('[name="' + p.key + '"]');
        if (cb) {
          cb.checked = v === 'true' || v === true;
          cb.dispatchEvent(new Event('change', { bubbles: true }));
        }
      } else if (p.widget === 'popup') {
        const fold = form.querySelector('[data-fold="' + p.key + '"]');
        if (!fold) return;
        const offValue = p.off_value !== undefined ? p.off_value : 0;
        const toggle = fold.querySelector('.fold-toggle');
        if (toggle) toggle.checked = String(v) !== String(offValue);
        const radios = Array.from(clusterFields.querySelectorAll('input[name="' + p.key + '__pn"]'));
        const hit = radios.find((r) => String(r.value) === String(v));
        radios.forEach((r) => { r.checked = r === hit; });
        if (toggle) toggle.dispatchEvent(new Event('change', { bubbles: true }));
      } else if (p.widget === 'seed_settings') {
        const inp = form.querySelector('[name="' + p.key + '"]');
        if (inp) {
          inp.value = String(v);
          inp.dispatchEvent(new Event('change', { bubbles: true }));
        }
      } else {
        setInput(p.key, String(v));
      }
    });
    applyVisibility();
    document.querySelector('.pane-form').scrollIntoView({ behavior: 'smooth', block: 'start' });
    histToast(txt('hist_imported', '已导入参数'));
  }

  let histToastTimer = null;
  function histToast(msg) {
    let box = $('histToast');
    if (!box) {
      box = el('div', 'hist-toast');
      box.id = 'histToast';
      document.body.appendChild(box);
    }
    box.textContent = msg;
    box.hidden = false;
    clearTimeout(histToastTimer);
    histToastTimer = setTimeout(() => { box.hidden = true; }, 1800);
  }

  function paintHistLimit() {
    historyLimitVal.textContent = histLimit + ' 条';
    historyLimit.disabled = !histEnabled;
    histLimitField.classList.toggle('is-off', !histEnabled);
    paintRange(historyLimit);
    historyTicks.querySelectorAll('.hist-tick').forEach((t) => {
      t.disabled = !histEnabled;
      t.classList.toggle('is-on', Number(t.dataset.n) === histLimit);
    });
  }

  function setHistLimit(n) {
    if (histLimits.indexOf(n) < 0 || n === histLimit) return;
    histLimit = n;
    historyLimit.value = String(n);
    histTrim();
    histSave();
    paintHistLimit();
    histRender();
  }

  let histScrollY = 0;
  function openHistory() {
    closeMenus();
    if (!sheetOverlay.hidden) closeSheet();
    histRender();
    histScrollY = window.scrollY;
    historyOverlay.hidden = false;
    document.body.style.top = '-' + histScrollY + 'px';
    document.body.classList.add('no-scroll');
  }

  function closeHistory() {
    historyOverlay.hidden = true;
    document.body.classList.remove('no-scroll');
    document.body.style.top = '';
    window.scrollTo(0, histScrollY);
  }

  /* 按当前引擎的档位重建滑块刻度并校正已选值；切换引擎时也要跟随。 */
  function syncHistLimitUI() {
    if (histLimits.indexOf(histLimit) < 0) histLimit = histDefLimit;
    historyLimit.value = String(histLimit);
    const lo = histLimits[0], hi = histLimits[histLimits.length - 1];
    const step = histLimits.length > 1 ? histLimits[1] - histLimits[0] : 1;
    historyLimit.min = String(lo);
    historyLimit.max = String(hi);
    historyLimit.step = String(step);
    clearNode(historyTicks);
    histLimits.forEach((n) => {
      const tick = el('button', 'hist-tick', String(n));
      tick.type = 'button';
      tick.dataset.n = String(n);
      tick.setAttribute('aria-label', txt('max_save', '最多保存') + ' ' + n + ' 条');
      tick.addEventListener('click', () => setHistLimit(n));
      historyTicks.appendChild(tick);
    });
    paintHistLimit();
    histRender();
  }

  function initHistory() {
    histRead();
    const trimmed = histRecords.length > histLimit;
    histTrim();
    if (trimmed) histSave();
    syncHistLimitUI();
    histReady = true;
    historyLimit.addEventListener('input', () => {
      const n = parseInt(historyLimit.value, 10);
      const snapped = histLimits.reduce((a, b) =>
        Math.abs(b - n) < Math.abs(a - n) ? b : a);
      if (snapped !== n) historyLimit.value = String(snapped);
      setHistLimit(snapped);
    });
    historySave.checked = histEnabled;
    historySave.addEventListener('change', () => {
      histEnabled = historySave.checked;
      try { localStorage.setItem(HIST_ENABLED_KEY, histEnabled ? '1' : '0'); } catch (e) {}
      paintHistLimit();
      histRender();
    });
    paintHistLimit();
    historyBtn.addEventListener('click', () => {
      if (historyOverlay.hidden) openHistory(); else closeHistory();
    });
    historyOverlay.addEventListener('click', (e) => {
      if (e.target.closest('[data-sheet-close]')) closeHistory();
    });
  }

  /* ── 生成流程 ─────────────────────────── */

  /* 提交前即时校验：直接执行 manifest.constraints 声明，与后端 pydantic 同源。 */
  function formValues(fd) {
    const values = {};
    fd.forEach((v, k) => { values[k] = v; });
    return values;
  }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    errorBox.hidden = true;
    emptyState.hidden = true;
    resultArea.hidden = true;
    progressWrap.hidden = false;
    progressBar.style.width = '0%';
    progressPct.textContent = '0%';
    progressText.textContent = '正在排队…';
    setState('生成中', 'running');
    setBusy(true);

    const outPane = document.querySelector('.pane-out');
    const box = outPane.getBoundingClientRect();
    if (box.top < 0 || box.top > window.innerHeight - 160) {
      outPane.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    const fd = new FormData(form);
    const engineId = engineSelect.value;
    fd.set('engine', engineId);
    /* 关掉的开关不会提交，归一化会回退默认值 true，导致关不掉。
       按引擎声明的所有 switch 补 false（default 为 true 的才需要补）。 */
    (currentEngine.params || []).forEach((p) => {
      if (p.widget === 'switch' && p.default === true && !fd.has(p.key)) {
        fd.set(p.key, 'false');
      }
    });

    const seedErr = validateConstraints(currentEngine, formValues(fd));
    if (seedErr) {
      progressWrap.hidden = true;
      setBusy(false);
      showError(seedErr);
      return;
    }

    try {
      const resp = await fetch(api('/api/generate'), { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || '服务器错误');
      histAdd(engineId, fd);
      poll(data.task_id);
    } catch (err) {
      progressWrap.hidden = true;
      showError(err.message);
    }
  });

  async function poll(taskId) {
    try {
      const resp = await fetch(api('/api/status/' + taskId));
      const task = await resp.json();
      if (task.error && task.status !== 'done') throw new Error(task.error);
      if (task.status === 'running' || task.status === 'queued') {
        const pct = task.total ? Math.round(task.progress / task.total * 100) : 0;
        progressBar.style.width = pct + '%';
        progressPct.textContent = pct + '%';
        progressText.textContent = task.progress
          ? '正在生成 ' + task.progress + ' / ' + task.total : '正在准备…';
        setTimeout(() => poll(taskId), 700);
        return;
      }
      if (task.status === 'error') {
        progressWrap.hidden = true;
        showError(task.error || '未知错误');
        return;
      }
      progressWrap.hidden = true;
      renderResult(taskId, task);
      setState('已完成', 'done');
      setBusy(false);
      if (window.matchMedia('(max-width: 980px)').matches) {
        document.querySelector('.pane-out').scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    } catch (err) {
      progressWrap.hidden = true;
      showError(err.message);
    }
  }

  /* ── 结果渲染 ─────────────────────────── */

  function statCell(label, value) {
    const wrap = el('div');
    wrap.appendChild(el('dt', null, label));
    wrap.appendChild(el('dd', null, value));
    return wrap;
  }

  function mapCard(taskId, m, seedText) {
    const card = el('article', 'map');
    const thumb = el('div', 'map-thumb');
    if (m.png) {
      const img = el('img');
      img.loading = 'lazy'; img.alt = '地图 ' + m.index + ' 预览';
      img.src = api('/api/preview/' + taskId + '/' + encodeURIComponent(m.png));
      thumb.appendChild(img);
    } else {
      thumb.classList.add('is-empty');
      thumb.appendChild(el('div', 'noimg', '未生成预览'));
    }
    const body = el('div', 'map-body');
    const title = el('div', 'map-title');
    title.appendChild(el('span', 'idx', '#' + String(m.index).padStart(2, '0')));
    title.appendChild(el('span', 'name', seedText || ('seed ' + m.seed)));
    const file = el('div', 'map-file', m.tmx);
    file.title = m.tmx;
    const stats = el('dl', 'map-stats');
    stats.append(
      statCell('陆地', Number(m.land).toFixed(1) + '%'),
      statCell('山地', Number(m.mountain).toFixed(1) + '%'),
      statCell('矿池', String(m.resources))
    );
    const conn = el('div', 'conn' + (m.connected ? '' : ' warn'));
    conn.appendChild(icon(m.connected ? 'i-check' : 'i-alert'));
    conn.appendChild(el('span', null, m.connected ? '出生点连通' : '出生点跨海，需海空连接'));
    const actions = el('div', 'map-actions');
    const dl = el('a', 'btn btn-primary btn-sm btn-map');
    dl.href = api('/api/map/' + taskId + '/' + encodeURIComponent(m.tmx));
    dl.setAttribute('download', m.tmx);
    dl.appendChild(icon('i-download'));
    dl.appendChild(el('span', null, '下载 .tmx'));
    actions.appendChild(dl);
    if (m.png) {
      const cover = el('a', 'btn btn-ghost btn-sm btn-cover');
      cover.href = api('/api/preview/' + taskId + '/' + encodeURIComponent(m.png));
      cover.setAttribute('download', m.png);
      cover.textContent = '封面'; cover.title = '下载封面 PNG';
      actions.appendChild(cover);
    }
    body.append(title, file, stats, conn, actions);
    card.append(thumb, body);
    return card;
  }

  function renderResult(taskId, task) {
    const maps = task.maps || [];
    const kb = task.zip_size ? Math.round(task.zip_size / 1024) : 0;
    $('sumCount').textContent = maps.length + ' 张';
    $('sumSize').textContent = task.size_label || '—';
    $('sumZip').textContent = kb ? kb + ' KB' : '—';
    const zip = $('downloadBtn');
    zip.href = api('/api/download/' + taskId);
    zip.setAttribute('download', 'rusted_warfare_maps_' + taskId + '.zip');
    $('manifestText').textContent = task.manifest || '';
    clearNode(mapGrid);
    maps.forEach((m) => mapGrid.appendChild(mapCard(taskId, m, task.seed_text)));
    resultArea.hidden = false;
    startTtl(task.ttl_left);
  }

  init();
})();
