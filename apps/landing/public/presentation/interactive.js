/* ==========================================================================
   CAFE Academic Presentation — Interactive Controllers
   Palette: Warm archival paper light theme (aligned with CAFE poster.css)
   Data: Verified numbers from CAFE EMNLP 2026 paper & case studies
   ========================================================================== */

(function () {
  'use strict';

  // Exact 50 sorted support-study question means from cafe-core run (grand mean = 1.31)
  const SUPPORT_50_Q_MEANS = [
    0.17, 0.57, 0.61, 0.61, 0.69, 0.75, 0.85, 0.86, 0.89, 0.96,
    0.99, 0.99, 0.99, 1.06, 1.07, 1.07, 1.12, 1.14, 1.21, 1.25,
    1.28, 1.32, 1.33, 1.39, 1.40, 1.43, 1.44, 1.46, 1.47, 1.47,
    1.47, 1.53, 1.54, 1.56, 1.56, 1.57, 1.57, 1.61, 1.62, 1.65,
    1.69, 1.69, 1.74, 1.74, 1.78, 1.78, 1.79, 1.82, 1.85, 1.93
  ];

  // Exact 18 retrieve x rerank x model configs (averaged over null prompt, p = 0.37)
  // Exact 6-point Pareto frontier across quality, cost, latency, and energy!
  const PARETO_CONFIGS = [
    { id: 0,  ret: 'Dense', rerank: 'LLM rerank', model: 'GPT-OSS 120B', q: 1.89, ci: 0.05, cost: 0.000785, lat: 14.7, energy: 391, tok: 2629, pareto: true },
    { id: 1,  ret: 'Dense', rerank: 'LLM rerank', model: 'GPT-OSS 20B',  q: 1.84, ci: 0.06, cost: 0.000525, lat: 12.5, energy: 314, tok: 2555, pareto: true },
    { id: 2,  ret: 'Dense', rerank: 'Cross-enc.', model: 'GPT-OSS 20B',  q: 1.81, ci: 0.07, cost: 0.000170, lat: 3.9,  energy: 49,  tok: 586,  pareto: true },
    { id: 3,  ret: 'Dense', rerank: 'Cross-enc.', model: 'GPT-OSS 120B', q: 1.80, ci: 0.07, cost: 0.000429, lat: 6.1,  energy: 126, tok: 658,  pareto: false },
    { id: 4,  ret: 'Dense', rerank: 'Cross-enc.', model: 'Gemma 3 4B',   q: 1.72, ci: 0.08, cost: 0.000072, lat: 2.1,  energy: 29,  tok: 407,  pareto: true },
    { id: 5,  ret: 'Dense', rerank: 'LLM rerank', model: 'Gemma 3 4B',   q: 1.72, ci: 0.08, cost: 0.000428, lat: 10.9, energy: 294, tok: 2377, pareto: false },
    { id: 6,  ret: 'Dense', rerank: 'None',       model: 'GPT-OSS 120B', q: 1.53, ci: 0.10, cost: 0.000396, lat: 5.5,  energy: 121, tok: 578,  pareto: false },
    { id: 7,  ret: 'Dense', rerank: 'None',       model: 'GPT-OSS 20B',  q: 1.43, ci: 0.11, cost: 0.000135, lat: 3.3,  energy: 44,  tok: 508,  pareto: false },
    { id: 8,  ret: 'BM25',  rerank: 'LLM rerank', model: 'GPT-OSS 120B', q: 1.43, ci: 0.10, cost: 0.000767, lat: 14.5, energy: 387, tok: 2627, pareto: false },
    { id: 9,  ret: 'BM25',  rerank: 'Cross-enc.', model: 'GPT-OSS 120B', q: 1.31, ci: 0.11, cost: 0.000413, lat: 5.8,  energy: 122, tok: 659,  pareto: false },
    { id: 10, ret: 'Dense', rerank: 'None',       model: 'Gemma 3 4B',   q: 1.29, ci: 0.11, cost: 0.000037, lat: 1.5,  energy: 24,  tok: 327,  pareto: true },
    { id: 11, ret: 'BM25',  rerank: 'LLM rerank', model: 'GPT-OSS 20B',  q: 1.29, ci: 0.11, cost: 0.000508, lat: 12.2, energy: 310, tok: 2558, pareto: false },
    { id: 12, ret: 'BM25',  rerank: 'Cross-enc.', model: 'GPT-OSS 20B',  q: 1.16, ci: 0.11, cost: 0.000152, lat: 3.6,  energy: 45,  tok: 589,  pareto: false },
    { id: 13, ret: 'BM25',  rerank: 'None',       model: 'GPT-OSS 120B', q: 0.80, ci: 0.11, cost: 0.000377, lat: 5.3,  energy: 117, tok: 577,  pareto: false },
    { id: 14, ret: 'BM25',  rerank: 'LLM rerank', model: 'Gemma 3 4B',   q: 0.79, ci: 0.12, cost: 0.000410, lat: 10.5, energy: 290, tok: 2376, pareto: false },
    { id: 15, ret: 'BM25',  rerank: 'Cross-enc.', model: 'Gemma 3 4B',   q: 0.69, ci: 0.11, cost: 0.000055, lat: 1.8,  energy: 25,  tok: 407,  pareto: false },
    { id: 16, ret: 'BM25',  rerank: 'None',       model: 'GPT-OSS 20B',  q: 0.65, ci: 0.11, cost: 0.000118, lat: 3.0,  energy: 40,  tok: 508,  pareto: false },
    { id: 17, ret: 'BM25',  rerank: 'None',       model: 'Gemma 3 4B',   q: 0.36, ci: 0.09, cost: 0.000020, lat: 1.2,  energy: 20,  tok: 328,  pareto: true }
  ];

  function onClick(el, fn) {
    if (!el) return;
    el.addEventListener('click', function (e) {
      e.stopPropagation();
      fn(e);
    });
  }

  // --------------------------------------------------------------------------
  // SLIDE 2: Arrow-Key Step-by-Step Animated CAIS Pipeline + Stage Spotlight
  // --------------------------------------------------------------------------
  function initCaisExplorer() {
    const slideEl = document.getElementById('slide-cais');
    const introView = document.getElementById('cais-intro-view');
    const pipelineView = document.getElementById('cais-pipeline-view');
    const flowLayer = document.getElementById('cais-flow-layer');
    const stepBadge = document.getElementById('cais-step-badge');
    const spotlight = document.getElementById('cais-spotlight');
    const outBox = document.getElementById('cais-out-box');
    if (!slideEl || !introView || !pipelineView || !flowLayer || !spotlight) return;

    const nodes = slideEl.querySelectorAll('.cais-node[data-cais]');
    const triggers = slideEl.querySelectorAll('.cais-step-trigger');
    const SVG_NS = 'http://www.w3.org/2000/svg';
    const STAGE_KEYS = ['retrieve', 'rerank', 'prompt', 'model'];

    const STAGES = {
      1: {
        key: 'retrieve',
        badge: 'Step 1 of 4 · Retrieval',
        badgeCls: 'pill pill-amber',
        accent: '#e6a600',
        kicker: '01 · RETRIEVAL',
        kickerColor: '#8f6100',
        title: 'Search company documents',
        desc: 'Searches 2,000 help-centre articles, billing terms, and refund guides to pull passages that match the question.',
        note: 'Raw search ranks the general monthly no-refund rule first, while the 14-day annual renewal grace policy sits lower.',
        ioLabel: 'Top 5 passages returned (from 2,000 policy docs)',
        ioHtml: [
          '<div class="cais-io-row"><span>Billing_Terms_§3.1: Monthly plans are non-refundable once billed</span><span>sim 0.85</span></div>',
          '<div class="cais-io-row win"><span>Billing_Terms_§4.2: 14-day grace period after annual auto-renewal</span><span>sim 0.80</span></div>',
          '<div class="cais-io-row"><span>Pricing_FAQ: Comparing monthly vs. annual seat pricing tiers</span><span>sim 0.75</span></div>',
          '<div class="cais-io-row win"><span>Support_SOP_19: Submit plan switch &amp; pro-rata refund in Billing Portal</span><span>sim 0.72</span></div>',
          '<div class="cais-io-row"><span>Security_Guide: Configuring SAML SSO for enterprise workspaces</span><span>sim 0.61</span></div>'
        ].join('')
      },
      2: {
        key: 'rerank',
        badge: 'Step 2 of 4 · Reranking',
        badgeCls: 'pill pill-blue',
        accent: '#2b648a',
        kicker: '02 · RERANKING',
        kickerColor: '#2b648a',
        title: 'Filter and reorder evidence',
        desc: 'Reads the customer question together with each retrieved paragraph, scores true relevance, and discards misleading rules.',
        note: 'Dropping the monthly no-refund clause prevents the model from wrongly refusing a valid annual-renewal refund.',
        ioLabel: 'Re-scored policy candidates (keep top 2)',
        ioHtml: [
          '<div class="cais-io-row win"><span>✓ Billing_Terms_§4.2: 14-day grace period after annual auto-renewal</span><span>0.96 · kept</span></div>',
          '<div class="cais-io-row win"><span>✓ Support_SOP_19: Submit plan switch &amp; pro-rata refund in Billing Portal</span><span>0.93 · kept</span></div>',
          '<div class="cais-io-row drop"><span>× Billing_Terms_§3.1: Monthly plans are non-refundable once billed</span><span>0.38 · dropped</span></div>',
          '<div class="cais-io-row drop"><span>× Pricing_FAQ: Comparing monthly vs. annual seat pricing tiers</span><span>0.21 · dropped</span></div>',
          '<div class="cais-io-row drop"><span>× Security_Guide: Configuring SAML SSO for enterprise workspaces</span><span>0.09 · dropped</span></div>'
        ].join('')
      },
      3: {
        key: 'prompt',
        badge: 'Step 3 of 4 · Prompt',
        badgeCls: 'pill pill-green',
        accent: '#2c7847',
        kicker: '03 · PROMPT',
        kickerColor: '#2c7847',
        title: 'Assemble instructions and context',
        desc: 'Combines the customer message, the surviving policy paragraphs, and support guidelines on tone and citations.',
        note: 'All blocks shown on the right enter the language model together as one structured prompt.',
        ioLabel: 'Assembled prompt sent to the model',
        ioHtml: [
          '<div class="cais-io-row" style="background:#eaf2f7;border-color:#a8c5d9;color:#1e4966;"><span>[System] Cite the exact billing policy section and state the portal steps.</span><span>rules</span></div>',
          '<div class="cais-io-row win"><span>[Evidence 1] Terms §4.2: Annual auto-renewals allow plan switch + pro-rata refund within 14 days.</span><span>reranked</span></div>',
          '<div class="cais-io-row win"><span>[Evidence 2] SOP 19: Request switch under Settings &gt; Billing &gt; Renewal Refund.</span><span>reranked</span></div>',
          '<div class="cais-io-row"><span>[Customer] Annual plan auto-renewed 5 days ago. Can we switch to monthly and get a refund?</span><span>input</span></div>'
        ].join('')
      },
      4: {
        key: 'model',
        badge: 'Step 4 of 4 · Final reply',
        badgeCls: 'pill pill-green',
        accent: '#2c7847',
        kicker: '04 · MODEL (LLM)',
        kickerColor: '#8f6100',
        title: 'Generate the final reply',
        desc: 'Reads the assembled policy context and writes the answer returned to the customer.',
        note: 'Every stage in this pipeline involves design choices that shape accuracy, latency, and operating cost.',
        ioLabel: 'Grounded reply delivered to the customer',
        ioHtml: [
          '<div class="cais-io-row win" style="display:block;font-family:var(--font-sans);font-size:13.5px;line-height:1.46;padding:11px 14px;">“Yes. Although regular monthly plans are non-refundable, Billing Terms §4.2 grants a 14-day grace period after an annual auto-renewal to switch to monthly billing and receive a pro-rata refund for unused months. Open Settings &gt; Billing &gt; Renewal Refund to submit the switch directly.”</div>',
          '<div class="cais-io-row"><span>Grounded citations: Billing Terms §4.2 + Support SOP 19</span><span>verified</span></div>'
        ].join('')
      }
    };

    let runId = 0;
    let activeTimers = [];
    let activeRafs = [];

    function clearRun() {
      runId += 1;
      activeTimers.forEach(function (t) { clearTimeout(t); });
      activeRafs.forEach(function (r) { cancelAnimationFrame(r); });
      activeTimers = [];
      activeRafs = [];
      flowLayer.innerHTML = '';
    }

    function schedule(id, ms, fn) {
      const t = setTimeout(function () {
        if (id === runId) fn();
      }, ms);
      activeTimers.push(t);
    }

    function svgEl(tag, attrs) {
      const el = document.createElementNS(SVG_NS, tag);
      if (attrs) {
        Object.keys(attrs).forEach(function (k) { el.setAttribute(k, attrs[k]); });
      }
      return el;
    }

    function easeInOut(t) {
      return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    }

    function easeOut(t) {
      return 1 - Math.pow(1 - t, 3);
    }

    function makeDocIcon(opts) {
      const g = svgEl('g', { opacity: '0' });
      const fill = opts.fill || '#ffffff';
      const stroke = opts.stroke || '#8f6100';
      const lineCol = opts.lineCol || '#c4b8a1';
      g.appendChild(svgEl('path', {
        d: 'M -7 -9 L 3 -9 L 7 -5 L 7 9 L -7 9 Z',
        fill: fill, stroke: stroke, 'stroke-width': '1.35', 'stroke-linejoin': 'round'
      }));
      g.appendChild(svgEl('path', {
        d: 'M 3 -9 L 3 -5 L 7 -5',
        fill: 'none', stroke: stroke, 'stroke-width': '1.1'
      }));
      g.appendChild(svgEl('line', { x1: '-4', y1: '-3', x2: '4', y2: '-3', stroke: lineCol, 'stroke-width': '1.2', 'stroke-linecap': 'round' }));
      g.appendChild(svgEl('line', { x1: '-4', y1: '1',  x2: '4', y2: '1',  stroke: lineCol, 'stroke-width': '1.2', 'stroke-linecap': 'round' }));
      g.appendChild(svgEl('line', { x1: '-4', y1: '5',  x2: '1.5', y2: '5', stroke: lineCol, 'stroke-width': '1.2', 'stroke-linecap': 'round' }));
      if (opts.tag) {
        g.appendChild(svgEl('rect', { x: '-13', y: '-18', width: '26', height: '10', rx: '3', fill: stroke }));
        const tx = svgEl('text', {
          x: '0', y: '-11', fill: '#ffffff',
          'font-family': 'IBM Plex Mono', 'font-size': '7.2', 'font-weight': '600',
          'text-anchor': 'middle'
        });
        tx.textContent = opts.tag;
        g.appendChild(tx);
      }
      flowLayer.appendChild(g);
      return g;
    }

    function makePillPacket(text, fill, stroke, textColor) {
      const g = svgEl('g', { opacity: '0' });
      const w = Math.max(44, text.length * 6.4 + 14);
      g.appendChild(svgEl('rect', {
        x: (-w / 2).toFixed(1), y: '-10', width: w.toFixed(1), height: '20', rx: '10',
        fill: fill, stroke: stroke, 'stroke-width': '1.4'
      }));
      const tx = svgEl('text', {
        x: '0', y: '3.5', fill: textColor,
        'font-family': 'IBM Plex Mono', 'font-size': '9', 'font-weight': '600',
        'text-anchor': 'middle'
      });
      tx.textContent = text;
      g.appendChild(tx);
      flowLayer.appendChild(g);
      return g;
    }

    function animateArc(id, el, p0, p1, p2, duration, opts) {
      const cfg = opts || {};
      const rot0 = cfg.rot0 || 0;
      const rot1 = cfg.rot1 || 0;
      const scale0 = cfg.scale0 || 0.86;
      const scale1 = cfg.scale1 || 1.0;
      const easeFn = cfg.ease === 'out' ? easeOut : easeInOut;
      const start = performance.now();

      function frame(now) {
        if (id !== runId) return;
        const raw = Math.min(1, (now - start) / duration);
        const t = easeFn(raw);
        const mt = 1 - t;
        const x = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0];
        const y = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1];
        const rot = rot0 + (rot1 - rot0) * t;
        const sc = scale0 + (scale1 - scale0) * Math.sin(Math.min(1, raw * 1.35) * Math.PI * 0.5);
        let op = 1;
        if (raw < 0.14) op = raw / 0.14;
        else if (raw > 0.80) op = (1 - raw) / 0.20;
        el.setAttribute('transform', 'translate(' + x.toFixed(1) + ',' + y.toFixed(1) + ') rotate(' + rot.toFixed(1) + ') scale(' + sc.toFixed(3) + ')');
        el.setAttribute('opacity', Math.max(0, Math.min(1, op)).toFixed(3));
        if (raw < 1) {
          activeRafs.push(requestAnimationFrame(frame));
        } else if (el.parentNode) {
          el.parentNode.removeChild(el);
        }
      }
      activeRafs.push(requestAnimationFrame(frame));
    }

    function setOutBox(done) {
      if (!outBox) return;
      outBox.setAttribute('fill', done ? '#edf7f0' : '#faf6ec');
      outBox.setAttribute('stroke', done ? '#2c7847' : '#c4b8a1');
      outBox.setAttribute('stroke-width', done ? '2.2' : '1.4');
    }

    function playStageAnimation(step) {
      const id = runId;
      if (step === 1) {
        const qPacket = makePillPacket('Ticket?', '#fdf4d7', '#e6a600', '#8f6100');
        animateArc(id, qPacket, [120, 109], [170, 93], [225, 109], 540);
        const docXs = [232, 253, 274, 295, 314];
        docXs.forEach(function (sx, idx) {
          schedule(id, idx * 90, function () {
            const d = makeDocIcon({ fill: '#ffffff', stroke: '#8f6100', lineCol: '#c4b8a1' });
            const endX = 248 + idx * 14;
            const ctrlX = (sx + endX) / 2 + (idx - 2) * 8;
            animateArc(id, d, [sx, 44], [ctrlX, 62], [endX, 82], 580, { rot0: (idx - 2) * 7, rot1: 0 });
          });
        });
      } else if (step === 2) {
        const items = [
          { y0: 91,  y1: 91,  win: false },
          { y0: 100, y1: 100, win: true },
          { y0: 109, y1: 109, win: false },
          { y0: 118, y1: 118, win: true },
          { y0: 127, y1: 127, win: false }
        ];
        items.forEach(function (it, idx) {
          schedule(id, idx * 70, function () {
            const d = makeDocIcon({
              fill: it.win ? '#edf7f0' : '#ffffff',
              stroke: it.win ? '#2c7847' : '#6d6354',
              lineCol: it.win ? '#8fc4a0' : '#c4b8a1'
            });
            animateArc(id, d, [345, it.y0], [398, it.y0 - 10], [452 + idx * 9, it.y1], 480);
          });
        });
        schedule(id, 480, function () {
          const drops = [
            { x0: 432, x1: 412, rot1: -22 },
            { x0: 470, x1: 470, rot1: 14 },
            { x0: 508, x1: 528, rot1: 24 }
          ];
          drops.forEach(function (dr, idx) {
            schedule(id, idx * 80, function () {
              const bad = makeDocIcon({ fill: '#fdedea', stroke: '#a64238', lineCol: '#d99a93', tag: 'drop' });
              animateArc(id, bad, [dr.x0, 150], [(dr.x0 + dr.x1) / 2, 165], [dr.x1, 180], 560, {
                rot0: 0, rot1: dr.rot1, ease: 'out'
              });
            });
          });
        });
      } else if (step === 3) {
        const winners = [
          { y0: 99,  y1: 101, tag: '§13' },
          { y0: 119, y1: 117, tag: 'Form' }
        ];
        winners.forEach(function (w, idx) {
          schedule(id, idx * 120, function () {
            const gd = makeDocIcon({ fill: '#edf7f0', stroke: '#2c7847', lineCol: '#7fb993', tag: w.tag });
            animateArc(id, gd, [538, w.y0], [590, w.y0 - 14], [648, w.y1], 580);
          });
        });
        const rules = [
          { sx: 642, ex: 652, tag: 'tone' },
          { sx: 688, ex: 678, tag: 'cite' }
        ];
        rules.forEach(function (rl, idx) {
          schedule(id, 130 + idx * 130, function () {
            const rd = makeDocIcon({ fill: '#eaf2f7', stroke: '#2b648a', lineCol: '#8ab0cb', tag: rl.tag });
            animateArc(id, rd, [rl.sx, 46], [(rl.sx + rl.ex) / 2, 65], [rl.ex, 84], 560);
          });
        });
      } else if (step === 4) {
        const ctxPkt = makePillPacket('prompt + §13', '#fdf4d7', '#8f6100', '#1d1b18');
        animateArc(id, ctxPkt, [735, 109], [785, 91], [838, 109], 540);
        schedule(id, 520, function () {
          nodes.forEach(function (n) {
            if (n.getAttribute('data-cais') === 'model') {
              n.classList.remove('stage-lit');
              n.classList.add('stage-done');
            }
          });
          const a4 = document.getElementById('cais-arr-4');
          if (a4) a4.classList.add('lit');
          const outPkt = makePillPacket('Reply ✓', '#edf7f0', '#2c7847', '#1d4a2c');
          animateArc(id, outPkt, [930, 109], [975, 91], [1022, 109], 480);
        });
        schedule(id, 960, function () {
          setOutBox(true);
        });
      }
    }

    function getStep() {
      let count = 0;
      triggers.forEach(function (tr) {
        if (tr.classList.contains('visible')) count += 1;
      });
      return count;
    }

    function renderStep(step, animate) {
      clearRun();

      if (step === 0) {
        introView.classList.remove('hidden');
        pipelineView.classList.remove('active');
        nodes.forEach(function (n) { n.classList.remove('stage-lit', 'stage-done'); });
        for (let i = 0; i <= 4; i++) {
          const arr = document.getElementById('cais-arr-' + i);
          if (arr) arr.classList.remove('lit');
        }
        setOutBox(false);
        return;
      }

      introView.classList.add('hidden');
      pipelineView.classList.add('active');

      const info = STAGES[step];
      if (!info) return;

      if (stepBadge) {
        stepBadge.className = info.badgeCls;
        stepBadge.textContent = info.badge;
      }

      nodes.forEach(function (n) {
        const key = n.getAttribute('data-cais');
        const idx = STAGE_KEYS.indexOf(key);
        const isDone = idx < step - 1 || (step === 4 && idx === 3 && !animate);
        const isLit = idx === step - 1 && !(step === 4 && !animate);
        n.classList.toggle('stage-done', isDone);
        n.classList.toggle('stage-lit', isLit);
      });

      for (let i = 0; i <= 4; i++) {
        const arr = document.getElementById('cais-arr-' + i);
        if (!arr) continue;
        const shouldLit = i < step || (step === 4 && i === 4 && !animate);
        arr.classList.toggle('lit', shouldLit);
      }

      setOutBox(step === 4 && !animate);

      spotlight.style.borderTopColor = info.accent;
      spotlight.innerHTML =
        '<div class="cais-spotlight-grid">' +
          '<div>' +
            '<div class="cais-spot-kicker" style="color:' + info.kickerColor + ';">' + info.kicker + '</div>' +
            '<h3 class="cais-spot-title">' + info.title + '</h3>' +
            '<p class="cais-spot-desc">' + info.desc + '</p>' +
            '<div class="cais-spot-note" style="border-left-color:' + info.accent + ';">' + info.note + '</div>' +
          '</div>' +
          '<div>' +
            '<div class="cais-io-heading">' + info.ioLabel + '</div>' +
            info.ioHtml +
          '</div>' +
        '</div>';

      if (animate) {
        playStageAnimation(step);
      }
    }

    Reveal.on('fragmentshown', function (ev) {
      if (Reveal.getCurrentSlide() !== slideEl) return;
      if (ev.fragment && ev.fragment.classList.contains('cais-step-trigger')) {
        renderStep(getStep(), true);
      }
    });

    Reveal.on('fragmenthidden', function (ev) {
      if (Reveal.getCurrentSlide() !== slideEl) return;
      if (ev.fragment && ev.fragment.classList.contains('cais-step-trigger')) {
        renderStep(getStep(), false);
      }
    });

    Reveal.on('slidechanged', function (ev) {
      if (ev.currentSlide === slideEl) {
        renderStep(getStep(), false);
      } else {
        clearRun();
      }
    });

    renderStep(getStep(), false);
  }

  // --------------------------------------------------------------------------
  // SLIDE 3: Click-to-Highlight 4-Step Visual Evaluation Pipeline
  // --------------------------------------------------------------------------
  function initEvalStepper() {
    const slideEl = document.getElementById('slide-eval-today');
    if (!slideEl) return;

    const cards = slideEl.querySelectorAll('.ev-card[data-ev-step]');
    const limitStrip = document.getElementById('ev-limit-strip');
    if (!cards.length) return;

    let activeStep = null;

    function apply(step) {
      activeStep = step;
      cards.forEach(function (c) {
        const s = c.getAttribute('data-ev-step');
        c.classList.toggle('active', step !== null && s === step);
        c.classList.toggle('dim', step !== null && s !== step);
      });
      if (limitStrip) {
        limitStrip.classList.toggle('dim', step !== null);
      }
    }

    cards.forEach(function (c) {
      onClick(c, function () {
        const s = c.getAttribute('data-ev-step');
        apply(activeStep === s ? null : s);
      });
    });

    Reveal.on('slidechanged', function (ev) {
      if (ev.currentSlide !== slideEl && activeStep !== null) {
        apply(null);
      }
    });
  }

  // --------------------------------------------------------------------------
  // SLIDE 7: Compound AI Live Crossing Wires & Config Generator (resets on leave)
  // --------------------------------------------------------------------------
  function initPipelineBuilder() {
    const slideEl = document.getElementById('slide-compound');
    const wrapEl = document.getElementById('pipe-flow-wrap');
    const svgEl = document.getElementById('pipe-cross-svg');
    const ioBox = document.getElementById('pipe-io-box');
    const judgeBox = document.getElementById('pipe-judge-box');
    const opts = document.querySelectorAll('#slide-compound .pipe-opt');
    const mathEl = document.getElementById('combo-math');
    const totalEl = document.getElementById('combo-total');
    const callsEl = document.getElementById('combo-calls');
    const chipsEl = document.getElementById('combo-chips');
    const countPill = document.getElementById('combo-count-pill');
    const deltaPill = document.getElementById('combo-delta-pill');
    if (!slideEl || !opts.length || !totalEl) return;

    const STAGES = ['retrieve', 'rerank', 'prompt', 'model'];
    let prevKeys = new Set();
    let prevEdgeKeys = new Set();
    let hoveredCfg = null;
    let deltaTimer = null;

    function getSelectedByStage() {
      return STAGES.map(function (st) {
        return Array.from(document.querySelectorAll('#slide-compound .pipe-opt.selected[data-stage="' + st + '"]'));
      });
    }

    function cartesian(groups) {
      let acc = [[]];
      groups.forEach(function (grp) {
        const next = [];
        acc.forEach(function (prefix) {
          grp.forEach(function (el) {
            next.push(prefix.concat([el]));
          });
        });
        acc = next;
      });
      return acc;
    }

    function cfgKey(combo) {
      return combo.map(function (el) { return el.getAttribute('data-val'); }).join('|');
    }

    function clearTrace() {
      hoveredCfg = null;
      opts.forEach(function (o) {
        o.classList.remove('trace-active');
        o.classList.remove('trace-dim');
      });
      if (svgEl) {
        svgEl.querySelectorAll('.pipe-wire, .pipe-dot').forEach(function (el) {
          el.classList.remove('trace');
          el.classList.remove('dim');
        });
      }
      if (chipsEl) {
        chipsEl.querySelectorAll('.cfg-chip.hovered').forEach(function (c) { c.classList.remove('hovered'); });
      }
    }

    function applyTrace(vals) {
      hoveredCfg = vals;
      opts.forEach(function (o) {
        const stIdx = STAGES.indexOf(o.getAttribute('data-stage'));
        const isMatch = o.classList.contains('selected') && o.getAttribute('data-val') === vals[stIdx];
        o.classList.toggle('trace-active', isMatch);
        o.classList.toggle('trace-dim', !isMatch);
      });
      if (!svgEl) return;
      const activeEdges = new Set([
        'io->' + vals[0],
        '0:' + vals[0] + '->1:' + vals[1],
        '1:' + vals[1] + '->2:' + vals[2],
        '2:' + vals[2] + '->3:' + vals[3],
        vals[3] + '->judge'
      ]);
      svgEl.querySelectorAll('.pipe-wire, .pipe-dot').forEach(function (el) {
        const ek = el.getAttribute('data-ekey');
        const on = activeEdges.has(ek);
        el.classList.toggle('trace', on);
        el.classList.toggle('dim', !on);
      });
    }

    function drawWires(animateNew) {
      if (!wrapEl || !svgEl || !ioBox || !judgeBox) return;
      const w = wrapEl.offsetWidth;
      const h = wrapEl.offsetHeight;
      if (!w || !h) return;

      const wrapRect = wrapEl.getBoundingClientRect();
      const sx = (wrapRect.width / w) || 1;
      const sy = (wrapRect.height / h) || 1;

      function pt(el, side) {
        const r = el.getBoundingClientRect();
        const x = ((side === 'right' ? r.right : r.left) - wrapRect.left) / sx;
        const y = ((r.top + r.height / 2) - wrapRect.top) / sy;
        return { x: x, y: y };
      }

      svgEl.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
      const groups = getSelectedByStage();
      const ioPt = pt(ioBox, 'right');
      const judgePt = pt(judgeBox, 'left');
      const nextEdgeKeys = new Set();
      let html = '';

      function addEdge(p1, p2, ekey) {
        nextEdgeKeys.add(ekey);
        const isNew = animateNew && !prevEdgeKeys.has(ekey);
        const dx = Math.max(8, (p2.x - p1.x) * 0.52);
        const d = 'M ' + p1.x.toFixed(1) + ',' + p1.y.toFixed(1) +
                  ' C ' + (p1.x + dx).toFixed(1) + ',' + p1.y.toFixed(1) + ' ' +
                  (p2.x - dx).toFixed(1) + ',' + p2.y.toFixed(1) + ' ' +
                  p2.x.toFixed(1) + ',' + p2.y.toFixed(1);
        const cls = 'pipe-wire' + (isNew ? ' new-wire' : '');
        const dash = isNew ? ' stroke-dasharray="140" stroke-dashoffset="140"' : '';
        html += '<path class="' + cls + '" data-ekey="' + ekey + '" d="' + d + '"' + dash + '/>';
        html += '<circle class="pipe-dot" data-ekey="' + ekey + '" cx="' + p1.x.toFixed(1) + '" cy="' + p1.y.toFixed(1) + '" r="2.6"/>';
        html += '<circle class="pipe-dot" data-ekey="' + ekey + '" cx="' + p2.x.toFixed(1) + '" cy="' + p2.y.toFixed(1) + '" r="2.6"/>';
      }

      // Q&A -> Stage 0
      groups[0].forEach(function (el) {
        addEdge(ioPt, pt(el, 'left'), 'io->' + el.getAttribute('data-val'));
      });
      // Stage s -> Stage s+1 (draws the exact Cartesian X-crossings!)
      for (let s = 0; s < 3; s++) {
        groups[s].forEach(function (a) {
          const pA = pt(a, 'right');
          const vA = a.getAttribute('data-val');
          groups[s + 1].forEach(function (b) {
            const pB = pt(b, 'left');
            const vB = b.getAttribute('data-val');
            addEdge(pA, pB, s + ':' + vA + '->' + (s + 1) + ':' + vB);
          });
        });
      }
      // Stage 3 -> LLM Judge
      groups[3].forEach(function (el) {
        addEdge(pt(el, 'right'), judgePt, el.getAttribute('data-val') + '->judge');
      });

      svgEl.innerHTML = html;
      prevEdgeKeys = nextEdgeKeys;
      if (hoveredCfg) applyTrace(hoveredCfg);
    }

    function recalc(animateNew) {
      const groups = getSelectedByStage();
      const counts = groups.map(function (g) { return Math.max(1, g.length); });
      const combos = cartesian(groups);
      const total = combos.length;

      mathEl.innerHTML =
        '<strong class="text-amber">' + counts[0] + '</strong> ret × ' +
        '<strong class="text-amber">' + counts[1] + '</strong> rr × ' +
        '<strong class="text-amber">' + counts[2] + '</strong> prm × ' +
        '<strong class="text-amber">' + counts[3] + '</strong> mod';
      totalEl.textContent = total;
      if (animateNew) {
        totalEl.classList.remove('bump');
        void totalEl.offsetWidth;
        totalEl.classList.add('bump');
      }
      callsEl.textContent = (total * 100).toLocaleString() + ' judged answers (50 Qs × 2 runs)';
      if (countPill) countPill.textContent = total + (total === 1 ? ' config' : ' configs');

      // Render live generated config chips
      if (chipsEl) {
        const nextKeys = new Set();
        let addedCount = 0;
        const dense = total > 12;
        const colsCls = total <= 3 ? 'cols-1' : (total <= 12 ? 'cols-2' : 'cols-3');
        chipsEl.className = 'combo-chips-wrap ' + colsCls;
        chipsEl.innerHTML = '';

        const sep = dense ? '<span class="cfg-sep">·</span>' : '<span class="cfg-sep">→</span>';
        combos.forEach(function (combo, idx) {
          const k = cfgKey(combo);
          nextKeys.add(k);
          const isNew = animateNew && prevKeys.size > 0 && !prevKeys.has(k);
          if (isNew) addedCount++;

          const chip = document.createElement('div');
          chip.className = 'cfg-chip' + (isNew ? ' spawn-new' : '');
          if (isNew) chip.style.animationDelay = Math.min(idx * 18, 220) + 'ms';

          const vals = combo.map(function (el) { return el.getAttribute('data-val'); });
          const labels = combo.map(function (el, i) {
            if (!dense) return el.getAttribute('data-val');
            const sh = el.getAttribute('data-short') || el.getAttribute('data-val');
            if (i === 1 && sh === 'Cross-enc.') return 'Cross';
            if (i === 1 && sh === 'LLM rr.') return 'LLM rr';
            if (i === 2 && sh === 'Stepwise') return 'Step';
            return sh;
          });
          const numStr = '#' + (idx + 1 < 10 ? '0' : '') + (idx + 1);
          const joiner = dense ? sep : (' ' + sep + ' ');
          chip.innerHTML = '<span class="cfg-idx">' + numStr + '</span><span>' + labels.join(joiner) + '</span>';

          chip.addEventListener('mouseenter', function () {
            chip.classList.add('hovered');
            applyTrace(vals);
          });
          chip.addEventListener('mouseleave', function () {
            clearTrace();
          });
          onClick(chip, function () {
            const same = hoveredCfg && hoveredCfg.join('|') === vals.join('|');
            clearTrace();
            if (!same) {
              chip.classList.add('hovered');
              applyTrace(vals);
            }
          });
          chipsEl.appendChild(chip);
        });

        if (deltaPill) {
          if (deltaTimer) clearTimeout(deltaTimer);
          if (animateNew && addedCount > 0) {
            deltaPill.textContent = '+' + addedCount + ' added';
            deltaPill.style.display = 'inline-block';
            deltaTimer = setTimeout(function () { deltaPill.style.display = 'none'; }, 2400);
          } else {
            deltaPill.style.display = 'none';
          }
        }
        prevKeys = nextKeys;
      }

      requestAnimationFrame(function () { drawWires(animateNew); });
    }

    function resetToDefault() {
      clearTrace();
      prevKeys = new Set();
      prevEdgeKeys = new Set();
      opts.forEach(function (opt) {
        const isDef = opt.hasAttribute('data-default');
        opt.classList.toggle('selected', isDef);
        const chk = opt.querySelector('.chk');
        if (chk) chk.textContent = isDef ? '✓' : '';
      });
      recalc(false);
    }

    opts.forEach(function (opt) {
      onClick(opt, function () {
        clearTrace();
        const st = opt.getAttribute('data-stage');
        const siblings = document.querySelectorAll('#slide-compound .pipe-opt.selected[data-stage="' + st + '"]');
        if (opt.classList.contains('selected') && siblings.length <= 1) return;
        opt.classList.toggle('selected');
        const chk = opt.querySelector('.chk');
        if (chk) chk.textContent = opt.classList.contains('selected') ? '✓' : '';
        recalc(true);
      });
    });

    Reveal.on('slidechanged', function (ev) {
      if (ev.currentSlide === slideEl) {
        requestAnimationFrame(function () { drawWires(false); });
        setTimeout(function () { drawWires(false); }, 120);
      } else {
        resetToDefault();
      }
    });

    window.addEventListener('resize', function () {
      if (Reveal.getCurrentSlide() === slideEl) {
        requestAnimationFrame(function () { drawWires(false); });
      }
    });

    resetToDefault();
  }

  // --------------------------------------------------------------------------
  // SLIDE 9: Formula & Vocabulary Highlighter
  // --------------------------------------------------------------------------
  function initVocabHighlight() {
    const tokens = document.querySelectorAll('.f-token[data-vkey]');
    const cards = document.querySelectorAll('.vocab-card[data-vkey]');
    const note = document.getElementById('vocab-live-note');
    if (!tokens.length || !cards.length) return;

    const notes = {
      resp: 'Response (score): the rubric grade assigned by the LLM judge to each reply (0 = wrong, 1 = partial, 2 = correct).',
      factor: 'Factors and levels: all four swappable components (retrieve, rerank, prompt, model) and the discrete options tested for each.',
      inter: 'Two-way interactions (^2): tests whether the gain from one component (such as dense retrieval or reranking) depends on another (such as model size).',
      block: 'Random question intercept (1 | question): every configuration answers the same 50 questions, separating item difficulty from pipeline effects.',
      noise: 'Replicates (k): running each configuration multiple times per question directly quantifies stochastic LLM variance.'
    };

    function activate(key) {
      tokens.forEach(function (t) { t.classList.toggle('active', t.getAttribute('data-vkey') === key); });
      cards.forEach(function (c) { c.classList.toggle('active', c.getAttribute('data-vkey') === key); });
      if (note && notes[key]) note.textContent = notes[key];
    }

    tokens.forEach(function (t) { onClick(t, function () { activate(t.getAttribute('data-vkey')); }); });
    cards.forEach(function (c) { onClick(c, function () { activate(c.getAttribute('data-vkey')); }); });
    activate('factor');
  }

  // --------------------------------------------------------------------------
  // SLIDE 13: Main Effects & Interactions (Pure Retrieve x Model Marginals)
  // --------------------------------------------------------------------------
  function initInteractionRegimes() {
    const svg = document.getElementById('inter-regime-svg');
    const titleEl = document.getElementById('inter-regime-title');
    const listEl = document.getElementById('inter-regime-list');
    const noteEl = document.getElementById('inter-regime-note');
    if (!svg) return;

    const yMap = function (v) { return 285 - v * 120; };
    const xs = [165, 470];

    const r = {
      title: 'Substitution (converging lines)',
      pill: 'F = 38.1 · p < 0.001',
      pillCls: 'pill-green',
      bullets: [
        'Under BM25 keyword search, GPT-OSS 120B leads Gemma 3 4B by 0.56 points (1.18 vs. 0.62).',
        'Under Dense retrieval, the gap shrinks to 0.16 points (1.74 vs. 1.58), and 20B (1.70) nearly matches 120B (1.74).',
        'Both x-positions average cleanly over the exact same reranker and prompt levels (no confounding).'
      ],
      note: 'Implication: strong retrieval compensates for a smaller, cheaper model.',
      big:   [1.18, 1.74],
      mid:   [1.03, 1.70],
      small: [0.62, 1.58]
    };

    if (titleEl) titleEl.innerHTML = r.title + ' <span class="pill ' + r.pillCls + '" style="margin-left:8px;">' + r.pill + '</span>';
    if (listEl) listEl.innerHTML = r.bullets.map(function (t) { return '<li>' + t + '</li>'; }).join('');
    if (noteEl) noteEl.textContent = r.note;

    const gapL = (r.big[0] - r.small[0]).toFixed(2);
    const gapR = (r.big[1] - r.small[1]).toFixed(2);

    function poly(arr, color, w, pos) {
      const pts = arr.map(function (v, idx) { return xs[idx] + ',' + yMap(v).toFixed(1); }).join(' ');
      const nodes = arr.map(function (v, idx) {
        let lx = xs[idx], ly = yMap(v) - 13, anchor = 'middle';
        if (pos === 'below') ly = yMap(v) + 22;
        else if (pos === 'mid') {
          if (idx === 0) { lx = xs[idx] + 14; ly = yMap(v) + 12; anchor = 'start'; }
          else { lx = xs[idx] + 13; ly = yMap(v) + 5; anchor = 'start'; }
        }
        return '<circle cx="' + xs[idx] + '" cy="' + yMap(v).toFixed(1) + '" r="6.5" fill="#ffffff" stroke="' + color + '" stroke-width="3"/>' +
               '<text x="' + lx + '" y="' + ly.toFixed(1) + '" fill="' + color + '" font-family="IBM Plex Mono" font-size="12.5" font-weight="600" text-anchor="' + anchor + '">' + v.toFixed(2) + '</text>';
      }).join('');
      return '<polyline points="' + pts + '" fill="none" stroke="' + color + '" stroke-width="' + w + '"/>' + nodes;
    }

    svg.innerHTML =
      [0, 0.5, 1.0, 1.5, 2.0].map(function (tick) {
        const yy = yMap(tick);
        return '<line x1="62" y1="' + yy + '" x2="575" y2="' + yy + '" stroke="#e8e1d4" stroke-width="1"/>' +
               '<text x="52" y="' + (yy + 4) + '" fill="#6d6354" font-family="IBM Plex Mono" font-size="11.5" text-anchor="end">' + tick.toFixed(1) + '</text>';
      }).join('') +
      '<line x1="62" y1="45" x2="62" y2="285" stroke="#c4b8a1" stroke-width="1.5"/>' +
      '<text x="165" y="314" fill="#1d1b18" font-family="IBM Plex Sans" font-size="14" font-weight="600" text-anchor="middle">BM25 (keyword)</text>' +
      '<text x="470" y="314" fill="#1d1b18" font-family="IBM Plex Sans" font-size="14" font-weight="600" text-anchor="middle">Dense (semantic RAG)</text>' +
      '<line x1="126" y1="' + yMap(r.big[0]) + '" x2="126" y2="' + yMap(r.small[0]) + '" stroke="#8f6100" stroke-width="1.8" stroke-dasharray="4 3"/>' +
      '<text x="118" y="' + ((yMap(r.big[0]) + yMap(r.small[0])) / 2 + 4) + '" fill="#8f6100" font-family="IBM Plex Mono" font-size="12.5" font-weight="600" text-anchor="end">Δ ' + gapL + '</text>' +
      '<line x1="526" y1="' + yMap(r.big[1]) + '" x2="526" y2="' + yMap(r.small[1]) + '" stroke="#2c7847" stroke-width="1.8" stroke-dasharray="4 3"/>' +
      '<text x="533" y="' + ((yMap(r.big[1]) + yMap(r.small[1])) / 2 + 4) + '" fill="#2c7847" font-family="IBM Plex Mono" font-size="12.5" font-weight="600" text-anchor="start">Δ ' + gapR + '</text>' +
      '<g>' +
        '<rect x="76" y="53" width="256" height="30" rx="5" fill="#faf6ec" stroke="#e2dacb" stroke-width="1"/>' +
        '<text x="88" y="72" fill="#6d6354" font-family="IBM Plex Mono" font-size="11.5" font-weight="600">Model:</text>' +
        '<line x1="138" y1="68" x2="154" y2="68" stroke="#d69600" stroke-width="3.4"/>' +
        '<circle cx="146" cy="68" r="4" fill="#ffffff" stroke="#d69600" stroke-width="2.2"/>' +
        '<text x="160" y="72" fill="#8f6100" font-family="IBM Plex Mono" font-size="11.5" font-weight="600">120B</text>' +
        '<line x1="202" y1="68" x2="218" y2="68" stroke="#2b648a" stroke-width="3"/>' +
        '<circle cx="210" cy="68" r="4" fill="#ffffff" stroke="#2b648a" stroke-width="2.2"/>' +
        '<text x="224" y="72" fill="#2b648a" font-family="IBM Plex Mono" font-size="11.5" font-weight="600">20B</text>' +
        '<line x1="260" y1="68" x2="276" y2="68" stroke="#7a7060" stroke-width="3"/>' +
        '<circle cx="268" cy="68" r="4" fill="#ffffff" stroke="#7a7060" stroke-width="2.2"/>' +
        '<text x="282" y="72" fill="#6d6354" font-family="IBM Plex Mono" font-size="11.5" font-weight="600">4B</text>' +
      '</g>' +
      poly(r.small, '#7a7060', 3.2, 'below') +
      poly(r.mid,   '#2b648a', 3.4, 'mid') +
      poly(r.big,   '#d69600', 4.2, 'above');
  }

  // --------------------------------------------------------------------------
  // SLIDE 12: Mixed-Effects / 50 Question Difficulty Visualizer (Responsive Hover)
  // --------------------------------------------------------------------------
  function initMixedModelViz() {
    const barsEl = document.getElementById('mm-qbars');
    const stackEl = document.getElementById('mm-var-stack');
    const statsEl = document.getElementById('mm-stats-readout');
    const hoverPill = document.getElementById('mm-hover-pill');
    if (!barsEl) return;

    const overallMean = (SUPPORT_50_Q_MEANS.reduce(function (a, b) { return a + b; }, 0) / SUPPORT_50_Q_MEANS.length).toFixed(2);
    const defaultPillText = 'Mean across 50 Qs: ' + overallMean + ' / 2.00';
    if (hoverPill) hoverPill.textContent = defaultPillText;

    barsEl.innerHTML = '';
    SUPPORT_50_Q_MEANS.forEach(function (m, idx) {
      const bar = document.createElement('div');
      bar.className = 'q-bar';
      bar.style.height = Math.max(4, (m / 2.0) * 100) + '%';
      bar.style.background = m < 0.7 ? '#a64238' : (m > 1.65 ? '#2c7847' : '#2b648a');
      bar.style.opacity = '0.9';
      bar.setAttribute('data-qidx', idx + 1);
      bar.setAttribute('data-qmean', m.toFixed(2));

      bar.addEventListener('mouseenter', function () {
        barsEl.classList.add('has-hover');
        barsEl.querySelectorAll('.q-bar.hovered').forEach(function (el) { el.classList.remove('hovered'); });
        bar.classList.add('hovered');
        if (hoverPill) {
          const tier = m < 0.7 ? 'hard' : (m > 1.65 ? 'easy' : 'moderate');
          hoverPill.className = 'pill ' + (m < 0.7 ? 'pill-red' : (m > 1.65 ? 'pill-green' : 'pill-blue'));
          hoverPill.textContent = 'Q' + (idx + 1) + ' of 50 (' + tier + ') · Mean: ' + m.toFixed(2) + ' / 2.00';
        }
      });

      barsEl.appendChild(bar);
    });

    barsEl.addEventListener('mouseleave', function () {
      barsEl.classList.remove('has-hover');
      barsEl.querySelectorAll('.q-bar.hovered').forEach(function (el) { el.classList.remove('hovered'); });
      if (hoverPill) {
        hoverPill.className = 'pill pill-blue';
        hoverPill.textContent = defaultPillText;
      }
    });

    if (stackEl) {
      stackEl.innerHTML =
        '<div class="var-seg" style="width:30%;background:#e6a600;color:#1d1b18;">Factors 30%</div>' +
        '<div class="var-seg" style="width:23%;background:#2b648a;color:#ffffff;">Questions 23%</div>' +
        '<div class="var-seg" style="width:47%;background:#e4ddd1;color:#4a4236;">Run noise 47%</div>';
    }

    if (statsEl) {
      statsEl.innerHTML =
        '<div class="grid-3" style="gap:10px;">' +
        '<div class="card-green" style="padding:10px 12px;"><div class="font-mono" style="font-size:10.5px;color:#2c7847;">Retrieval F</div><div class="font-serif" style="font-size:23px;font-weight:700;color:#2c7847;">1448.9</div></div>' +
        '<div class="card-blue" style="padding:10px 12px;"><div class="font-mono" style="font-size:10.5px;color:#2b648a;">Linear ICC</div><div class="font-serif" style="font-size:23px;font-weight:700;color:#2b648a;">0.31</div></div>' +
        '<div class="card-blue" style="padding:10px 12px;"><div class="font-mono" style="font-size:10.5px;color:#2b648a;">CLMM latent ICC</div><div class="font-serif" style="font-size:23px;font-weight:700;color:#2b648a;">0.46</div></div>' +
        '</div>';
    }
  }

  // --------------------------------------------------------------------------
  // SLIDE 12: CLMM Latent Quality Curve (Warm Paper Palette)
  // --------------------------------------------------------------------------
  function initClmmSlider() {
    const slider = document.getElementById('clmm-eta-slider');
    const presets = document.querySelectorAll('[data-clmm-eta]');
    const svg = document.getElementById('clmm-svg');
    const p0El = document.getElementById('clmm-p0');
    const p1El = document.getElementById('clmm-p1');
    const p2El = document.getElementById('clmm-p2');
    const orEl = document.getElementById('clmm-or');
    const etaLabel = document.getElementById('clmm-eta-val');
    if (!slider || !svg) return;

    const theta1 = 1.584;
    const theta2 = 3.435;
    function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
    function pdf(x, mu) { const e = Math.exp(-(x - mu)); return e / Math.pow(1 + e, 2); }

    function render(eta) {
      slider.value = eta;
      etaLabel.textContent = (eta >= 0 ? '+' : '') + eta.toFixed(2);
      const p0 = sigmoid(theta1 - eta);
      const p01 = sigmoid(theta2 - eta);
      const p1 = Math.max(0, p01 - p0);
      const p2 = Math.max(0, 1 - p01);
      const oddsRatio = Math.exp(eta);

      p0El.textContent = Math.round(p0 * 100) + '%';
      p1El.textContent = Math.round(p1 * 100) + '%';
      p2El.textContent = Math.round(p2 * 100) + '%';
      orEl.textContent = oddsRatio >= 10 ? oddsRatio.toFixed(1) + '×' : oddsRatio.toFixed(2) + '×';

      presets.forEach(function (b) {
        b.classList.toggle('active', Math.abs(parseFloat(b.getAttribute('data-clmm-eta')) - eta) < 0.05);
      });

      const xMin = -3.0, xMax = 9.0;
      const sx = function (x) { return 28 + ((x - xMin) / (xMax - xMin)) * 544; };
      const sy = function (y) { return 212 - (y / 0.27) * 172; };

      function area(fromX, toX) {
        let d = 'M ' + sx(fromX).toFixed(1) + ',212 ';
        for (let i = 0; i <= 40; i++) {
          const x = fromX + (toX - fromX) * (i / 40);
          d += 'L ' + sx(x).toFixed(1) + ',' + sy(pdf(x, eta)).toFixed(1) + ' ';
        }
        return d + 'L ' + sx(toX).toFixed(1) + ',212 Z';
      }

      let refPath = '', curPath = '';
      for (let i = 0; i <= 90; i++) {
        const x = xMin + (xMax - xMin) * (i / 90);
        const cmd = i === 0 ? 'M ' : 'L ';
        refPath += cmd + sx(x).toFixed(1) + ',' + sy(pdf(x, 0)).toFixed(1) + ' ';
        curPath += cmd + sx(x).toFixed(1) + ',' + sy(pdf(x, eta)).toFixed(1) + ' ';
      }

      const xT1 = sx(theta1), xT2 = sx(theta2);
      svg.innerHTML =
        '<path d="' + area(xMin, theta1) + '" fill="rgba(166,66,56,0.18)"/>' +
        '<path d="' + area(theta1, theta2) + '" fill="rgba(230,166,0,0.22)"/>' +
        '<path d="' + area(theta2, xMax) + '" fill="rgba(44,120,71,0.20)"/>' +
        '<path d="' + refPath + '" fill="none" stroke="#9c8f78" stroke-width="1.6" stroke-dasharray="5 4"/>' +
        '<path d="' + curPath + '" fill="none" stroke="#1d1b18" stroke-width="2.8"/>' +
        '<line x1="28" y1="212" x2="572" y2="212" stroke="#c4b8a1" stroke-width="1.5"/>' +
        '<line x1="' + xT1.toFixed(1) + '" y1="24" x2="' + xT1.toFixed(1) + '" y2="212" stroke="#6d6354" stroke-width="1.6" stroke-dasharray="4 3"/>' +
        '<line x1="' + xT2.toFixed(1) + '" y1="24" x2="' + xT2.toFixed(1) + '" y2="212" stroke="#6d6354" stroke-width="1.6" stroke-dasharray="4 3"/>' +
        '<text x="' + (xT1 - 6).toFixed(1) + '" y="232" fill="#383128" font-family="IBM Plex Mono" font-size="11.5" text-anchor="end">θ₁ = +1.58</text>' +
        '<text x="' + (xT2 + 6).toFixed(1) + '" y="232" fill="#383128" font-family="IBM Plex Mono" font-size="11.5" text-anchor="start">θ₂ = +3.44</text>' +
        '<text x="' + ((28 + xT1) / 2).toFixed(1) + '" y="36" fill="#a64238" font-family="IBM Plex Mono" font-size="11.5" font-weight="600" text-anchor="middle">Score 0 (incorrect)</text>' +
        '<text x="' + ((xT1 + xT2) / 2).toFixed(1) + '" y="36" fill="#8f6100" font-family="IBM Plex Mono" font-size="11.5" font-weight="600" text-anchor="middle">1</text>' +
        '<text x="' + ((xT2 + 572) / 2).toFixed(1) + '" y="36" fill="#2c7847" font-family="IBM Plex Mono" font-size="11.5" font-weight="600" text-anchor="middle">Score 2 (correct)</text>';
    }

    slider.addEventListener('input', function (e) { e.stopPropagation(); render(parseFloat(slider.value)); });
    slider.addEventListener('click', function (e) { e.stopPropagation(); });
    presets.forEach(function (b) { onClick(b, function () { render(parseFloat(b.getAttribute('data-clmm-eta'))); }); });
    render(4.81);
  }

  // --------------------------------------------------------------------------
  // SLIDE 13: Results Tabs
  // --------------------------------------------------------------------------
  function initCafeDashboard() {
    const tabs = document.querySelectorAll('[data-dash-tab]');
    const panes = document.querySelectorAll('[data-dash-pane]');
    if (!tabs.length) return;
    function openTab(name) {
      tabs.forEach(function (t) { t.classList.toggle('active', t.getAttribute('data-dash-tab') === name); });
      panes.forEach(function (p) { p.style.display = p.getAttribute('data-dash-pane') === name ? 'block' : 'none'; });
    }
    tabs.forEach(function (t) { onClick(t, function () { openTab(t.getAttribute('data-dash-tab')); }); });
    openTab('attribution');
  }

  // --------------------------------------------------------------------------
  // SLIDE 14: Cost / Latency / Energy Pareto Explorer + 95% CI Tie Band
  // --------------------------------------------------------------------------
  function initParetoExplorer() {
    const btnCost = document.getElementById('btn-pareto-cost');
    const btnLat = document.getElementById('btn-pareto-lat');
    const btnEnergy = document.getElementById('btn-pareto-energy');
    const btnTie = document.getElementById('btn-pareto-tie');
    const svg = document.getElementById('pareto-svg');
    const detail = document.getElementById('pareto-detail');
    if (!btnCost || !btnLat || !svg) return;

    let xMode = 'cost';
    let selectedId = 2; // Dense + Cross-enc. + GPT-OSS 20B (Pareto sweet spot)
    let showTieBand = false;

    function selectConfig(c) {
      selectedId = c.id;
      const rrTxt = c.rerank === 'None' ? 'No reranker' : c.rerank;
      detail.innerHTML =
        '<div class="card-label ' + (c.pareto ? 'green' : 'red') + '">' +
        (c.pareto ? 'Pareto-optimal configuration' : 'Dominated configuration') + '</div>' +
        '<div class="font-serif" style="font-size:19.5px;font-weight:700;margin-bottom:4px;">' + c.ret + ' + ' + rrTxt + ' + ' + c.model + '</div>' +
        '<div class="font-mono text-muted" style="font-size:11.5px;margin-bottom:12px;">averaged over prompt (p = 0.37) · ~' + c.tok + ' tok/answer</div>' +
        '<div class="grid-2" style="gap:10px;margin-bottom:12px;">' +
        '<div class="card-soft" style="padding:10px 12px;"><div class="font-mono text-muted" style="font-size:10.5px;">Mean quality (95% CI)</div><div class="font-serif" style="font-size:22px;font-weight:700;color:#8f6100;">' + c.q.toFixed(2) + ' <span style="font-size:12px;font-family:IBM Plex Mono;color:#6d6354;">±' + c.ci.toFixed(2) + '</span></div></div>' +
        '<div class="card-soft" style="padding:10px 12px;"><div class="font-mono text-muted" style="font-size:10.5px;">Cost / 1,000 Qs</div><div class="font-serif" style="font-size:22px;font-weight:700;color:#2b648a;">$' + (c.cost * 1000).toFixed(2) + '</div></div>' +
        '<div class="card-soft" style="padding:10px 12px;"><div class="font-mono text-muted" style="font-size:10.5px;">Mean latency</div><div class="font-serif" style="font-size:21px;font-weight:700;">' + c.lat.toFixed(1) + ' s</div></div>' +
        '<div class="card-soft" style="padding:10px 12px;"><div class="font-mono text-muted" style="font-size:10.5px;">Energy / 1,000 Qs</div><div class="font-serif" style="font-size:21px;font-weight:700;color:#2c7847;">' + c.energy + ' Wh</div></div>' +
        '</div>' +
        '<p style="font-size:13.3px;color:#383128;margin:0;line-height:1.45;">' +
        (c.id === 2  ? 'Pareto sweet spot: 1.81 quality at $0.17, 3.9 s, and 49 Wh per 1,000 answers. Statistically tied with 120B + LLM rerank (p = 0.092), saving 78% cost and 87% energy.' :
         c.id === 0  ? 'Highest mean quality (1.89), at $0.78, 14.7 s per answer, and 391 Wh per 1,000 answers.' :
         c.id === 4  ? 'Low-cost Gemma 3 4B option with Dense + Cross-encoder: 1.72 quality at $0.07, 2.1 s, and 29 Wh per 1,000 answers.' :
         c.id === 17 ? 'Keyword baseline (BM25 + Gemma 3 4B): 0.36 quality at $0.02 and 20 Wh per 1,000 answers.' :
         c.pareto ? 'No other configuration achieves higher quality without higher cost, latency, or energy.' :
         'Another configuration achieves equal or higher quality at lower cost, latency, and energy.') +
        '</p>';
    }

    function render() {
      btnCost.classList.toggle('active', xMode === 'cost');
      btnLat.classList.toggle('active', xMode === 'lat');
      if (btnEnergy) btnEnergy.classList.toggle('active', xMode === 'energy');
      if (btnTie) {
        btnTie.classList.toggle('btn-green', showTieBand);
        btnTie.classList.toggle('active', showTieBand);
      }

      const padL = 58, padR = 24, padT = 26, padB = 46;
      const W = 670, H = 350;
      const xMax = xMode === 'cost' ? 0.84 : (xMode === 'lat' ? 16 : 420);
      const sx = function (v) { return padL + (v / xMax) * (W - padL - padR); };
      const sy = function (q) { return H - padB - ((q - 0.2) / 1.85) * (H - padT - padB); };
      const getX = function (c) {
        if (xMode === 'cost') return c.cost * 1000;
        if (xMode === 'lat') return c.lat;
        return c.energy;
      };

      const sorted = PARETO_CONFIGS.slice().sort(function (a, b) { return getX(a) - getX(b); });
      const front2D = [];
      let bestQ = -1;
      sorted.forEach(function (c) {
        if (c.q > bestQ + 0.001) { front2D.push(c); bestQ = c.q; }
      });
      const frontIds = new Set(front2D.map(function (c) { return c.id; }));

      const yTicks = [0.4, 0.8, 1.2, 1.6, 2.0];
      const xTicks = xMode === 'cost' ? [0, 0.2, 0.4, 0.6, 0.8]
                   : (xMode === 'lat' ? [0, 4, 8, 12, 16] : [0, 100, 200, 300, 400]);
      const xTitle = xMode === 'cost' ? 'Estimated cost per 1,000 answers (USD)'
                   : (xMode === 'lat' ? 'Mean latency per answer (seconds)' : 'Estimated energy per 1,000 answers (Wh)');
      let html = '';

      yTicks.forEach(function (t) {
        const y = sy(t).toFixed(1);
        html += '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" stroke="#ebe4d8" stroke-width="1"/>';
        html += '<text x="' + (padL - 9) + '" y="' + (parseFloat(y) + 4) + '" fill="#6d6354" font-family="IBM Plex Mono" font-size="11" text-anchor="end">' + t.toFixed(1) + '</text>';
      });
      xTicks.forEach(function (t) {
        const x = sx(t).toFixed(1);
        const lbl = xMode === 'cost' ? '$' + t.toFixed(2) : (xMode === 'lat' ? t + ' s' : t + ' Wh');
        html += '<line x1="' + x + '" y1="' + padT + '" x2="' + x + '" y2="' + (H - padB) + '" stroke="#ebe4d8" stroke-width="1"/>';
        html += '<text x="' + x + '" y="' + (H - padB + 18) + '" fill="#6d6354" font-family="IBM Plex Mono" font-size="11" text-anchor="middle">' + lbl + '</text>';
      });

      // Optional 95% CI Statistical Tie Band across top configs [1.74, 1.94]
      if (showTieBand) {
        const yTop = sy(1.94), yBot = sy(1.74);
        html += '<rect x="' + padL + '" y="' + yTop.toFixed(1) + '" width="' + (W - padL - padR) + '" height="' + (yBot - yTop).toFixed(1) + '" fill="rgba(44,120,71,0.14)"/>';
        html += '<line x1="' + padL + '" y1="' + yTop.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yTop.toFixed(1) + '" stroke="#2c7847" stroke-width="1.2" stroke-dasharray="4 3"/>';
        html += '<line x1="' + padL + '" y1="' + yBot.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yBot.toFixed(1) + '" stroke="#2c7847" stroke-width="1.2" stroke-dasharray="4 3"/>';
        html += '<rect x="195" y="' + (yBot + 8).toFixed(1) + '" width="430" height="23" rx="4" fill="#edf5ef" stroke="#9fc9ad" stroke-width="1"/>';
        html += '<text x="410" y="' + (yBot + 23).toFixed(1) + '" fill="#1f5e36" font-family="IBM Plex Mono" font-size="10.8" font-weight="600" text-anchor="middle">95% CI overlap (paired p = 0.092) · save 78% cost &amp; 87% energy</text>';
      }

      html += '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (H - padB) + '" stroke="#c4b8a1" stroke-width="1.5"/>';
      html += '<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="#c4b8a1" stroke-width="1.5"/>';
      html += '<text x="' + ((padL + W - padR) / 2) + '" y="' + (H - 8) + '" fill="#383128" font-family="IBM Plex Sans" font-size="12.5" text-anchor="middle">' + xTitle + '</text>';
      html += '<text x="16" y="' + ((padT + H - padB) / 2) + '" fill="#383128" font-family="IBM Plex Sans" font-size="12.5" text-anchor="middle" transform="rotate(-90 16 ' + ((padT + H - padB) / 2) + ')">Mean quality (0 to 2)</text>';

      const fPts = front2D.map(function (c) { return sx(getX(c)).toFixed(1) + ',' + sy(c.q).toFixed(1); }).join(' ');
      html += '<polyline points="' + fPts + '" fill="none" stroke="#2c7847" stroke-width="2.2" stroke-dasharray="6 4"/>';

      const elbow = PARETO_CONFIGS[2];
      const top = PARETO_CONFIGS[0];
      const topLblY = (sy(1.94) - 6).toFixed(1);
      html += '<text x="' + (sx(getX(elbow)) + 4) + '" y="' + topLblY + '" fill="#8f6100" font-family="IBM Plex Mono" font-size="11" font-weight="600">Dense + Cross-enc. + 20B (1.81)</text>';
      html += '<text x="' + (sx(getX(top)) - 4) + '" y="' + topLblY + '" fill="#2c7847" font-family="IBM Plex Mono" font-size="11" font-weight="600" text-anchor="end">LLM rerank + 120B (1.89)</text>';

      PARETO_CONFIGS.forEach(function (c) {
        const cx = sx(getX(c)).toFixed(1);
        const cy = sy(c.q).toFixed(1);
        const isFront = frontIds.has(c.id);
        const isSel = c.id === selectedId;
        const fill = isSel ? '#e6a600' : (isFront ? '#2c7847' : '#a89f91');
        const r = isSel ? 8.5 : (isFront ? 6 : 4.8);
        html += '<circle class="pareto-dot" data-pid="' + c.id + '" cx="' + cx + '" cy="' + cy + '" r="' + r + '" fill="' + fill + '" stroke="' + (isSel ? '#1d1b18' : '#ffffff') + '" stroke-width="' + (isSel ? 2.4 : 1.4) + '" opacity="' + (isFront || isSel ? 1 : 0.65) + '"/>';
      });

      svg.innerHTML = html;
      svg.querySelectorAll('.pareto-dot').forEach(function (dot) {
        onClick(dot, function () {
          selectConfig(PARETO_CONFIGS[parseInt(dot.getAttribute('data-pid'), 10)]);
          render();
        });
      });
    }

    onClick(btnCost, function () { xMode = 'cost'; render(); });
    onClick(btnLat, function () { xMode = 'lat'; render(); });
    onClick(btnEnergy, function () { xMode = 'energy'; render(); });
    onClick(btnTie, function () { showTieBand = !showTieBand; render(); });
    selectConfig(PARETO_CONFIGS[2]);
    render();
  }

  // --------------------------------------------------------------------------
  // SLIDE 18: CAFE Web App Capability Screenshots Switcher
  // --------------------------------------------------------------------------
  function initDemoScreenshots() {
    const btns = document.querySelectorAll('[data-demo-shot]');
    const img = document.getElementById('demo-shot-img');
    const urlBar = document.getElementById('demo-shot-url');
    const titleEl = document.getElementById('demo-shot-title');
    const caption = document.getElementById('demo-shot-caption');
    if (!btns.length || !img) return;

    const shots = {
      techniques: {
        src: './assets/screens/cap_techniques.png',
        url: 'cafe-ai.de/demo/techniques',
        title: 'Pipeline & factor registry',
        cap: 'Discovers composed pipelines automatically and lists every swappable stage, level, and per-call cost.'
      },
      rubrics: {
        src: './assets/screens/cap_rubrics.png',
        url: 'cafe-ai.de/demo/rubrics',
        title: 'Rubrics & scale-matched judging',
        cap: 'Define grading levels (0 / 1 / 2), judge prompts, and scale type (ordinal CLMM, continuous LMM, or binary GLMM).'
      },
      results: {
        src: './assets/screens/webui_results.png',
        url: 'cafe-ai.de/demo/results',
        title: 'Attribution, filters & Pareto results',
        cap: 'Interactive Type-II ANOVA attribution, marginal means, filtering by question metadata, and cost-quality trade-offs.'
      },
      raters: {
        src: './assets/screens/cap_raters.png',
        url: 'cafe-ai.de/demo/raters',
        title: 'Blind human rating & Krippendorff α',
        cap: 'Collect blind human grades on a stratified sample and track inter-rater and judge-human agreement live.'
      }
    };

    function show(k) {
      if (!shots[k]) return;
      btns.forEach(function (b) { b.classList.toggle('active', b.getAttribute('data-demo-shot') === k); });
      img.src = shots[k].src;
      if (urlBar) urlBar.textContent = shots[k].url;
      if (titleEl) titleEl.textContent = shots[k].title;
      if (caption) caption.textContent = shots[k].cap;
    }

    btns.forEach(function (b) { onClick(b, function () { show(b.getAttribute('data-demo-shot')); }); });
    show('techniques');
  }

  // --------------------------------------------------------------------------
  // SLIDE 16: Scrollable Full-Script & print(result.report()) Modals
  // --------------------------------------------------------------------------
  function initCodeModals() {
    const overlay = document.getElementById('cafe-modal-overlay');
    const titleEl = document.getElementById('cafe-modal-title');
    const kickerEl = document.getElementById('cafe-modal-kicker');
    const bodyEl = document.getElementById('cafe-modal-body');
    const closeBtn = document.getElementById('cafe-modal-close');
    const triggers = document.querySelectorAll('[data-open-modal]');
    if (!overlay || !bodyEl || !triggers.length) return;

    const FULL_SCRIPT_HTML =
      '<pre class="modal-code-pre">' +
      '<span class="cm">"""End-to-end cafe-core study for the 4-factor Customer Support Assistant (36 configs)."""</span>\n' +
      '<span class="kw">import</span> cafe\n\n' +
      '<span class="cm"># 1. Dataset: 50 customer support questions with gold reference answers</span>\n' +
      'support_qa = [\n' +
      '    {\n' +
      '        <span class="str">"id"</span>: <span class="str">"q01"</span>,\n' +
      '        <span class="str">"text"</span>: <span class="str">"Our annual plan auto-renewed 5 days ago. Can we switch to monthly and get a refund?"</span>,\n' +
      '        <span class="str">"reference"</span>: <span class="str">"Yes (Terms §4.2). 14-day grace period; submit under Settings &gt; Billing &gt; Renewal Refund."</span>,\n' +
      '        <span class="str">"category"</span>: <span class="str">"billing_refunds"</span>,\n' +
      '    },\n' +
      '    {\n' +
      '        <span class="str">"id"</span>: <span class="str">"q02"</span>,\n' +
      '        <span class="str">"text"</span>: <span class="str">"We upgraded to Enterprise yesterday. How do we enable SAML SSO login?"</span>,\n' +
      '        <span class="str">"reference"</span>: <span class="str">"Upload your IdP metadata XML under Admin Console &gt; Security &gt; SAML SSO."</span>,\n' +
      '        <span class="str">"category"</span>: <span class="str">"enterprise_sso"</span>,\n' +
      '    },\n' +
      '    <span class="cm"># ... 48 more customer-support Q&amp;A items</span>\n' +
      ']\n\n' +
      '<span class="cm"># 2. Rubric: scale_type="ordinal" tells CAFE to fit R\'s ordinal::clmm()</span>\n' +
      'rubric = cafe.Rubric(\n' +
      '    name=<span class="str">"correctness_0_2"</span>,\n' +
      '    scale_type=<span class="str">"ordinal"</span>,\n' +
      '    levels=[\n' +
      '        cafe.Level(<span class="num">0</span>, <span class="str">"incorrect"</span>, <span class="str">"Factually wrong, hallucinated, or off-topic."</span>),\n' +
      '        cafe.Level(<span class="num">1</span>, <span class="str">"partial"</span>,   <span class="str">"Partly correct, but misses a key deadline or policy step."</span>),\n' +
      '        cafe.Level(<span class="num">2</span>, <span class="str">"correct"</span>,   <span class="str">"Factually complete and matches the policy reference."</span>),\n' +
      '    ],\n' +
      '    instruction=<span class="str">"Grade whether ANSWER correctly answers QUESTION using REFERENCE."</span>,\n' +
      ')\n\n' +
      '<span class="cm"># 3. Pipeline stages: all techniques are async def; cost &amp; energy tracked per stage</span>\n' +
      'pipe = cafe.Pipeline()\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"retrieve"</span>, <span class="str">"bm25"</span>, cost_usd=<span class="num">0.000008</span>, energy_wh=<span class="num">0.002</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">ret_bm25</span>(ctx, query): <span class="kw">return</span> bm25_index.search(query, k=<span class="num">12</span>)\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"retrieve"</span>, <span class="str">"dense"</span>, cost_usd=<span class="num">0.000025</span>, energy_wh=<span class="num">0.006</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">ret_dense</span>(ctx, query): <span class="kw">return</span> dense_index.search(query, k=<span class="num">12</span>)\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"rerank"</span>, <span class="str">"none"</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">rr_none</span>(ctx, query, docs): <span class="kw">return</span> docs[:<span class="num">2</span>]\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"rerank"</span>, <span class="str">"rerank_ce"</span>, cost_usd=<span class="num">0.000035</span>, energy_wh=<span class="num">0.005</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">rr_ce</span>(ctx, query, docs): <span class="kw">return</span> cross_encoder.rank(query, docs)[:<span class="num">2</span>]\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"rerank"</span>, <span class="str">"rerank_llm"</span>, energy_wh=<span class="num">0.270</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">rr_llm</span>(ctx, query, docs): <span class="kw">return await</span> llm_rerank(query, docs, top=<span class="num">2</span>)\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"prompt"</span>, <span class="str">"plain"</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">p_plain</span>(ctx, query, docs): <span class="kw">return</span> format_plain(query, docs)\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"prompt"</span>, <span class="str">"stepwise"</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">p_stepwise</span>(ctx, query, docs): <span class="kw">return</span> format_stepwise(query, docs)\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"model"</span>, <span class="str">"gemma-3-4b"</span>, energy_wh=<span class="num">0.018</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">gen_4b</span>(ctx, msgs): <span class="kw">return await</span> cafe.complete(<span class="str">"openrouter/google/gemma-3-4b-it"</span>, msgs)\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"model"</span>, <span class="str">"gpt-oss-20b"</span>, energy_wh=<span class="num">0.038</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">gen_20b</span>(ctx, msgs): <span class="kw">return await</span> cafe.complete(<span class="str">"openrouter/openai/gpt-oss-20b"</span>, msgs)\n\n' +
      '<span class="dec">@pipe.technique</span>(<span class="str">"model"</span>, <span class="str">"gpt-oss-120b"</span>, energy_wh=<span class="num">0.115</span>)\n' +
      '<span class="kw">async def</span> <span class="fn">gen_120b</span>(ctx, msgs): <span class="kw">return await</span> cafe.complete(<span class="str">"openrouter/openai/gpt-oss-120b"</span>, msgs)\n\n' +
      '<span class="dec">@pipe.compose</span>\n' +
      '<span class="kw">async def</span> <span class="fn">support_assistant</span>(config, item, ctx):\n' +
      '    docs = <span class="kw">await</span> ctx.run(<span class="str">"retrieve"</span>, query=item[<span class="str">"text"</span>])\n' +
      '    top  = <span class="kw">await</span> ctx.run(<span class="str">"rerank"</span>,   query=item[<span class="str">"text"</span>], docs=docs)\n' +
      '    msgs = <span class="kw">await</span> ctx.run(<span class="str">"prompt"</span>,   query=item[<span class="str">"text"</span>], docs=top)\n' +
      '    <span class="kw">return await</span> ctx.run(<span class="str">"model"</span>,    msgs=msgs)\n\n' +
      '<span class="cm"># 4. Build the 2×3×2×3 = 36-config full factorial study &amp; run</span>\n' +
      'study = cafe.Study(\n' +
      '    name=<span class="str">"support-rag"</span>,\n' +
      '    system=pipe,\n' +
      '    factors=[pipe.factor(<span class="str">"retrieve"</span>), pipe.factor(<span class="str">"rerank"</span>),\n' +
      '             pipe.factor(<span class="str">"prompt"</span>),   pipe.factor(<span class="str">"model"</span>)],\n' +
      '    dataset=support_qa,\n' +
      '    rubric=rubric,\n' +
      '    judge=cafe.LLMJudge(<span class="str">"openrouter/deepseek/deepseek-v4-pro"</span>),\n' +
      '    replications=<span class="num">2</span>,\n' +
      ')\n\n' +
      '<span class="kw">print</span>(study.preflight().show())        <span class="cm"># dry-run 1 item/config + cost estimate</span>\n' +
      'result = study.evaluate(checkpoint_path=<span class="str">"support_run.jsonl"</span>)\n' +
      '<span class="kw">print</span>(result.report())                 <span class="cm"># descriptive, ANOVA, Cohen\'s d, CLMM</span>\n' +
      '<span class="kw">print</span>(cafe.pareto(result).show())      <span class="cm"># quality / cost / latency / tokens front</span>\n' +
      'cafe.answer_sheet(result, path=<span class="str">"blind_human_audit.csv"</span>, raters=(<span class="str">"human_a"</span>, <span class="str">"human_b"</span>))\n' +
      '</pre>';

    const REPORT_OUTPUT_HTML =
      '<pre class="modal-report-pre">' +
      '<span class="rep-dim">&gt;&gt;&gt; print(result.report())   # actual cafe-core output (middle config rows cut for brevity)</span>\n' +
      '3600 answers · 36 configs · 50 inputs · 3600 ratings\n' +
      'best: model=gpt-oss-120b·prompt=plain·rerank=rerank_llm·retrieve=dense\n\n' +
      'pipeline: 3600 answers  →  3600 judged  →  <span class="rep-ok">3600 usable verdict(s)</span>\n\n' +
      '<span class="rep-bar">────────────────────────────────────────────────────────────</span>\n' +
      '<span class="rep-head">DESCRIPTIVE — means &amp; best configuration</span>\n' +
      '<span class="rep-bar">────────────────────────────────────────────────────────────</span>\n' +
      'verdicts: 3600   factors: retrieve, rerank, prompt, model\n\n' +
      'overall mean quality: <span class="rep-ok">1.31</span>  (n=3600)\n\n' +
      'per-configuration mean quality:\n' +
      '  <span class="rep-ok">1.89</span>  (n=100)  model=gpt-oss-120b·prompt=plain·rerank=rerank_llm·retrieve=dense\n' +
      '  <span class="rep-ok">1.89</span>  (n=100)  model=gpt-oss-120b·prompt=stepwise·rerank=rerank_llm·retrieve=dense\n' +
      '  1.85  (n=100)  model=gpt-oss-20b·prompt=plain·rerank=rerank_llm·retrieve=dense\n' +
      '  <span class="rep-star">1.84</span>  (n=100)  model=gpt-oss-20b·prompt=plain·rerank=rerank_ce·retrieve=dense\n' +
      '  1.84  (n=100)  model=gpt-oss-20b·prompt=stepwise·rerank=rerank_llm·retrieve=dense\n' +
      '  1.81  (n=100)  model=gpt-oss-120b·prompt=stepwise·rerank=rerank_ce·retrieve=dense\n' +
      '  <span class="rep-dim">  [... 28 intermediate rows omitted for brevity ...]</span>\n' +
      '  0.39  (n=100)  model=gemma-3-4b·prompt=stepwise·rerank=none·retrieve=bm25\n' +
      '  <span class="rep-red">0.34</span>  (n=100)  model=gemma-3-4b·prompt=plain·rerank=none·retrieve=bm25\n\n' +
      'per-factor marginal means:\n' +
      '  <span class="rep-blue">retrieve</span>:\n' +
      '     bm25             mean=0.94  n=1800\n' +
      '     dense            mean=1.67  n=1800\n' +
      '  <span class="rep-blue">rerank</span>:\n' +
      '     none             mean=1.01  n=1200\n' +
      '     rerank_ce        mean=1.42  n=1200\n' +
      '     rerank_llm       mean=1.49  n=1200\n' +
      '  <span class="rep-blue">prompt</span>:\n' +
      '     plain            mean=1.30  n=1800\n' +
      '     stepwise         mean=1.31  n=1800\n' +
      '  <span class="rep-blue">model</span>:\n' +
      '     gemma-3-4b       mean=1.09  n=1200\n' +
      '     gpt-oss-120b     mean=1.46  n=1200\n' +
      '     gpt-oss-20b      mean=1.36  n=1200\n\n' +
      'best configuration: model=gpt-oss-120b·prompt=plain·rerank=rerank_llm·retrieve=dense  (mean 1.89)\n\n' +
      '<span class="rep-bar">────────────────────────────────────────────────────────────</span>\n' +
      '<span class="rep-head">INFERENTIAL — linear model, questions as blocks (significance &amp; effect sizes)</span>\n' +
      '<span class="rep-bar">────────────────────────────────────────────────────────────</span>\n' +
      'verdict ~ question + (retrieve + rerank + prompt + model)^2\n' +
      '  Type-II ANOVA, blocked by question, up to 2-way   (n=3600, α=0.05)\n\n' +
      'per-term effects  (F-test, p, partial η²;  \'×\' = interaction):\n' +
      '  term                     F          p   partial η²     \n' +
      '  retrieve           1448.92     0.0000        0.291   <span class="rep-star">***</span>\n' +
      '  rerank              242.47     0.0000        0.121   <span class="rep-star">***</span>\n' +
      '  model               129.91     0.0000        0.069   <span class="rep-star">***</span>\n' +
      '  retrieve × model     38.07     0.0000        0.021   <span class="rep-star">***</span>\n' +
      '  retrieve × rerank     6.29     0.0019        0.004   <span class="rep-star">**</span>\n' +
      '  <span class="rep-dim">prompt × model        2.24     0.1068        0.001</span>\n' +
      '  <span class="rep-dim">rerank × model        0.99     0.4123        0.001</span>\n' +
      '  <span class="rep-dim">prompt                0.81     0.3696        0.000</span>\n' +
      '  <span class="rep-dim">retrieve × prompt     0.81     0.3696        0.000</span>\n' +
      '  <span class="rep-dim">rerank × prompt       0.73     0.4833        0.000</span>\n' +
      '  <span class="rep-dim">Signif. codes:  0 \'***\' 0.001 \'**\' 0.01 \'*\' 0.05 \'.\' 0.1 \' \' 1</span>\n\n' +
      'effect sizes — Cohen\'s d (magnitude of the gap; 0.2 small, 0.5 medium, 0.8 large):\n' +
      '  retrieve: bm25 vs dense            d = <span class="rep-ok">-0.98</span>   95% CI [-1.04, -0.91]\n' +
      '  rerank: none vs rerank_ce          d = <span class="rep-ok">-0.49</span>   95% CI [-0.57, -0.41]\n' +
      '  rerank: none vs rerank_llm         d = <span class="rep-ok">-0.60</span>   95% CI [-0.68, -0.51]\n' +
      '  rerank: rerank_ce vs rerank_llm    d = -0.10   95% CI [-0.18, -0.02]\n' +
      '  <span class="rep-dim">prompt: plain vs stepwise          d = -0.02   95% CI [-0.09, +0.04]</span>\n' +
      '  model: gemma-3-4b vs gpt-oss-120b  d = <span class="rep-blue">-0.44</span>   95% CI [-0.53, -0.36]\n' +
      '  model: gemma-3-4b vs gpt-oss-20b   d = <span class="rep-blue">-0.32</span>   95% CI [-0.40, -0.24]\n' +
      '  model: gpt-oss-120b vs gpt-oss-20b d = +0.12   95% CI [+0.04, +0.20]\n\n' +
      'variance components:  between-question σ² = 0.153 · residual σ² = 0.339 · <span class="rep-blue">ICC = 0.311</span>\n\n' +
      '<span class="rep-bar">────────────────────────────────────────────────────────────</span>\n' +
      '<span class="rep-head">ORDINAL — cumulative-link mixed model (verdicts as ordered categories)</span>\n' +
      '<span class="rep-bar">────────────────────────────────────────────────────────────</span>\n' +
      'ordinal CLMM — verdict ~ (1 | input_id) + (retrieve + rerank + prompt + model)^2   (n=3600, logLik=-2389.5, α=0.05)\n\n' +
      'fixed effects (ordinal log-odds of a higher score; + = better):\n' +
      '  term                                     estimate          p     \n' +
      '  retrieve=dense                             <span class="rep-ok">+3.298</span>     0.0000   <span class="rep-star">***</span>\n' +
      '  rerank=rerank_ce                           <span class="rep-ok">+1.509</span>     0.0000   <span class="rep-star">***</span>\n' +
      '  rerank=rerank_llm                          <span class="rep-ok">+1.659</span>     0.0000   <span class="rep-star">***</span>\n' +
      '  <span class="rep-dim">prompt=stepwise                            +0.255     0.1969</span>\n' +
      '  model=gpt-oss-120b                         <span class="rep-blue">+1.753</span>     0.0000   <span class="rep-star">***</span>\n' +
      '  model=gpt-oss-20b                          <span class="rep-blue">+1.329</span>     0.0000   <span class="rep-star">***</span>\n' +
      '  retrieve=dense × model=gpt-oss-120b        <span class="rep-red">-0.934</span>     0.0000   <span class="rep-star">***</span>\n' +
      '  retrieve=dense × model=gpt-oss-20b         <span class="rep-red">-0.662</span>     0.0012   <span class="rep-star">**</span>\n' +
      '  <span class="rep-dim">  [... 11 remaining 2-way interaction terms omitted for brevity ...]</span>\n' +
      '  <span class="rep-dim">Signif. codes:  0 \'***\' 0.001 \'**\' 0.01 \'*\' 0.05 \'.\' 0.1 \' \' 1</span>\n' +
      '  thresholds (cut-points between levels):  0|1 +1.584 · 1|2 +3.435\n' +
      '  variance components:  between-question σ_u² = 2.783 (σ_u = 1.668) · latent residual π²/3 = 3.290 · <span class="rep-blue">ICC = 0.458</span>\n\n' +
      '<span class="rep-dim">&gt;&gt;&gt; print(cafe.pareto(result).show())   # separate call — Pareto frontier rows shown</span>\n' +
      'Pareto frontier over quality, cost, latency, tokens (11 of 36 configs optimal):\n\n' +
      '    configuration                                                      quality      cost   latency   tokens\n' +
      '  <span class="rep-star">★</span> model=gpt-oss-120b·prompt=plain·rerank=rerank_llm·retrieve=dense      1.89  0.000786     14.70     2609\n' +
      '  <span class="rep-star">★</span> model=gpt-oss-20b·prompt=plain·rerank=rerank_llm·retrieve=dense       1.85  0.000525     12.48     2536\n' +
      '  <span class="rep-star">★</span> <span class="rep-ok">model=gpt-oss-20b·prompt=plain·rerank=rerank_ce·retrieve=dense        1.84  0.000170      3.94      569</span>\n' +
      '  <span class="rep-star">★</span> model=gemma-3-4b·prompt=stepwise·rerank=rerank_ce·retrieve=dense      1.76  0.000072      2.12      425\n' +
      '  <span class="rep-star">★</span> model=gemma-3-4b·prompt=stepwise·rerank=none·retrieve=dense           1.35  0.000037      1.56      344\n' +
      '  <span class="rep-star">★</span> model=gemma-3-4b·prompt=plain·rerank=none·retrieve=bm25               0.34  0.000020      1.24      311\n' +
      '  <span class="rep-dim">  [... 30 remaining rows omitted for brevity ...]</span>\n' +
      '  <span class="rep-dim">★ = Pareto-optimal (not dominated on every objective by another config)</span>\n' +
      '</pre>';

    const MODALS = {
      code: {
        kicker: 'support_study.py · Complete runnable CAFE script',
        title: 'Dataset, rubric, composed pipeline, and study setup',
        html: FULL_SCRIPT_HTML
      },
      report: {
        kicker: 'Terminal output · print(result.report())',
        title: 'CAFE statistical report (4-factor support assistant study)',
        html: REPORT_OUTPUT_HTML
      }
    };

    function openModal(kind) {
      const spec = MODALS[kind];
      if (!spec) return;
      kickerEl.textContent = spec.kicker;
      titleEl.textContent = spec.title;
      bodyEl.innerHTML = spec.html;
      overlay.classList.add('open');
      overlay.setAttribute('aria-hidden', 'false');
      bodyEl.scrollTop = 0;
      if (window.Reveal) Reveal.configure({ keyboard: false });
      bodyEl.focus();
    }

    function closeModal() {
      if (!overlay.classList.contains('open')) return;
      overlay.classList.remove('open');
      overlay.setAttribute('aria-hidden', 'true');
      if (window.Reveal) Reveal.configure({ keyboard: true });
    }

    triggers.forEach(function (btn) {
      onClick(btn, function () { openModal(btn.getAttribute('data-open-modal')); });
    });

    onClick(closeBtn, closeModal);
    overlay.addEventListener('click', function (e) {
      if (e.target === overlay) closeModal();
    });
    overlay.addEventListener('wheel', function (e) { e.stopPropagation(); }, { passive: true });

    document.addEventListener('keydown', function (e) {
      if (!overlay.classList.contains('open')) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        closeModal();
      } else if (e.key === 'ArrowDown' || e.key === 'PageDown' || e.key === ' ') {
        e.preventDefault();
        bodyEl.scrollBy({ top: e.key === 'ArrowDown' ? 60 : 280, behavior: 'smooth' });
      } else if (e.key === 'ArrowUp' || e.key === 'PageUp') {
        e.preventDefault();
        bodyEl.scrollBy({ top: e.key === 'ArrowUp' ? -60 : -280, behavior: 'smooth' });
      }
    }, true);
  }

  // --------------------------------------------------------------------------
  // SLIDE 17: CAFE Component Architecture Spotlight (Click any component)
  // --------------------------------------------------------------------------
  function initArchDiagram() {
    const slideEl = document.getElementById('slide-arch');
    const nodes = document.querySelectorAll('#arch-svg .arch-node[data-arch-node]');
    const edges = document.querySelectorAll('#arch-svg .arch-edge[data-arch-edge]');
    const noteEl = document.getElementById('arch-live-note');
    if (!slideEl || !nodes.length) return;

    const defaultNote = '<strong>Layered design:</strong> all experimental design and statistics live once in <code>cafe-core</code>; both Python scripts and the Dockerised web app consume the exact same package.';
    const notes = {
      webapp: '<strong>CAFE Web Application (Docker Compose):</strong> React/Vite UI talks via REST to a FastAPI backend backed by PostgreSQL 16. FastAPI directly imports and runs <code>cafe-core</code> so web results match Python scripts identically.',
      python: '<strong>Researchers &amp; Engineers:</strong> install <code>cafe-core</code> directly via pip and run factorial studies from Python scripts, Jupyter notebooks, or the <code>cafe</code> CLI.',
      core:   '<strong>cafe-core Python Package (Apache-2.0):</strong> encapsulates factorial design, async execution with telemetry, LLM judging + Krippendorff\'s α, and Python + R statistical models in one reusable library.',
      infra:  '<strong>External Runtimes &amp; Storage:</strong> <code>cafe-core</code> manages async calls to LLM/RAG providers, invokes R (<code>ordinal::clmm</code> / <code>lme4::glmer</code>) via subprocess, and writes resumable JSONL checkpoints and blind human audit CSVs.'
    };

    let active = null;
    function apply(key) {
      active = key;
      nodes.forEach(function (n) {
        const k = n.getAttribute('data-arch-node');
        n.classList.toggle('active', key !== null && k === key);
        n.classList.toggle('dim', key !== null && k !== key);
      });
      edges.forEach(function (e) {
        const pair = (e.getAttribute('data-arch-edge') || '').split(' ');
        e.classList.toggle('dim', key !== null && pair.indexOf(key) === -1);
      });
      if (noteEl) noteEl.innerHTML = key && notes[key] ? notes[key] : defaultNote;
    }

    nodes.forEach(function (n) {
      onClick(n, function () {
        const k = n.getAttribute('data-arch-node');
        apply(active === k ? null : k);
      });
    });

    Reveal.on('slidechanged', function (ev) {
      if (ev.currentSlide !== slideEl && active !== null) apply(null);
    });
  }

  // --------------------------------------------------------------------------
  // HUD & Reveal Boot
  // --------------------------------------------------------------------------
  function updateHud(slide) {
    const hudTop = document.getElementById('deck-hud-top');
    const secLabel = document.getElementById('hud-section-label');
    const counter = document.getElementById('hud-counter');
    if (!slide) return;

    const num = Reveal.getIndices().h + 1;
    const total = Reveal.getTotalSlides();
    if (hudTop) hudTop.classList.toggle('hidden', num === 1);
    if (secLabel) secLabel.textContent = slide.getAttribute('data-section') || '';
    if (counter) {
      const p = num < 10 ? '0' + num : '' + num;
      const t = total < 10 ? '0' + total : '' + total;
      counter.innerHTML = '<strong>' + p + '</strong> / ' + t;
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    Reveal.initialize({
      width: 1280,
      height: 720,
      margin: 0.03,
      minScale: 0.2,
      maxScale: 2.0,
      center: false,
      hash: true,
      controls: true,
      controlsTutorial: false,
      progress: true,
      slideNumber: false,
      transition: 'fade',
      transitionSpeed: 'fast',
      backgroundTransition: 'none',
      plugins: []
    }).then(function () {
      updateHud(Reveal.getCurrentSlide());
      initCaisExplorer();
      initEvalStepper();
      initPipelineBuilder();
      initVocabHighlight();
      initInteractionRegimes();
      initMixedModelViz();
      initClmmSlider();
      initCafeDashboard();
      initParetoExplorer();
      initDemoScreenshots();
      initCodeModals();
      initArchDiagram();

      const fsBtn = document.getElementById('btn-fullscreen');
      if (fsBtn) {
        onClick(fsBtn, function () {
          if (!document.fullscreenElement) {
            document.documentElement.requestFullscreen().catch(function () {});
          } else {
            document.exitFullscreen().catch(function () {});
          }
        });
        document.addEventListener('fullscreenchange', function () {
          fsBtn.textContent = document.fullscreenElement ? '⛶ Exit fullscreen' : '⛶ Fullscreen';
        });
      }
    });

    Reveal.on('slidechanged', function (ev) {
      updateHud(ev.currentSlide);
    });
  });
})();
