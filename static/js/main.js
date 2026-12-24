// CooperScene Website Scripts

document.addEventListener('DOMContentLoaded', function () {

  // --- Navbar burger toggle (mobile) ---
  var burger = document.querySelector('.navbar-burger');
  var menu = document.querySelector('.navbar-menu');
  if (burger && menu) {
    burger.addEventListener('click', function () {
      burger.classList.toggle('is-active');
      menu.classList.toggle('is-active');
    });
  }

  // --- Close mobile menu on link click ---
  var navLinks = document.querySelectorAll('.navbar-menu .navbar-item');
  navLinks.forEach(function (link) {
    link.addEventListener('click', function () {
      if (burger && menu) {
        burger.classList.remove('is-active');
        menu.classList.remove('is-active');
      }
    });
  });

  // --- Active navbar highlight on scroll ---
  var sections = document.querySelectorAll('section[id]');
  var navItems = document.querySelectorAll('.navbar-menu .navbar-item[href^="#"]');

  function onScroll() {
    var scrollPos = window.scrollY + 100;
    sections.forEach(function (section) {
      var top = section.offsetTop;
      var height = section.offsetHeight;
      var id = section.getAttribute('id');
      if (scrollPos >= top && scrollPos < top + height) {
        navItems.forEach(function (item) {
          item.classList.remove('is-active');
          if (item.getAttribute('href') === '#' + id) {
            item.classList.add('is-active');
          }
        });
      }
    });
  }
  window.addEventListener('scroll', onScroll);
  onScroll();

  // --- Benchmark task tabs ---
  var taskTabs = document.querySelectorAll('.task-tab');
  taskTabs.forEach(function (tab) {
    tab.addEventListener('click', function () {
      var target = tab.getAttribute('data-tab');
      var parent = tab.closest('.tabs-wrapper');

      parent.querySelectorAll('.task-tab').forEach(function (t) {
        t.classList.remove('is-active');
      });
      parent.querySelectorAll('.tab-content').forEach(function (c) {
        c.classList.remove('is-active');
      });

      tab.classList.add('is-active');
      parent.querySelector('#' + target).classList.add('is-active');
    });
  });

  // --- Interactive benchmark tables: agent filter + column sorting ---
  document.querySelectorAll('.benchmark-table').forEach(function (table) {
    var tbody = table.querySelector('tbody');
    if (!tbody || !table.tHead) return;
    table.classList.add('js-enhanced');

    // Flatten first-column rowspans so rows can be filtered/sorted independently
    var carry = null, carryLeft = 0;
    Array.prototype.slice.call(tbody.rows).forEach(function (row) {
      var first = row.cells[0];
      if (first && first.rowSpan > 1) {
        carry = first;
        carryLeft = first.rowSpan - 1;
        first.removeAttribute('rowspan');
      } else if (carryLeft > 0) {
        row.insertBefore(carry.cloneNode(true), row.cells[0]);
        carryLeft--;
      }
    });

    // Rank column, revealed when a sort is active
    var rankTh = document.createElement('th');
    rankTh.className = 'rank-cell';
    rankTh.rowSpan = table.tHead.rows.length;
    rankTh.textContent = '#';
    table.tHead.rows[0].insertBefore(rankTh, table.tHead.rows[0].cells[0]);
    Array.prototype.slice.call(tbody.rows).forEach(function (row) {
      row.insertCell(0).className = 'rank-cell';
    });

    var allRows = Array.prototype.slice.call(tbody.rows);
    var defaultOrder = allRows.slice();
    var activeFilter = null;
    var sortState = null;

    function agentOf(row) {
      var cell = row.querySelector('.agent-config');
      return cell ? cell.textContent.trim() : '';
    }

    // Every sortable column gets "best value" highlighting - which class
    // marks it and which direction wins is read straight off the static
    // markup (data-col/data-sort on the header, whether the column is
    // under the muted "col-unlimited" group) instead of hardcoding
    // per-table column numbers.
    var bestColumns = [];
    table.querySelectorAll('th[data-col]').forEach(function (th) {
      var col = parseInt(th.getAttribute('data-col'), 10);
      var sampleCell = null;
      for (var i = 0; i < allRows.length; i++) {
        if (allRows[i].cells[col]) { sampleCell = allRows[i].cells[col]; break; }
      }
      if (!sampleCell) return;
      var className = sampleCell.classList.contains('col-unlimited') ? 'best-unlimited' : 'best';
      bestColumns.push({ index: col, className: className, dir: th.getAttribute('data-sort') || 'desc' });
    });

    // "Best" always means the single best value per column among whatever
    // rows are currently visible - across the whole table when unfiltered,
    // or just among the filtered subset once an agent config is picked.
    function updateBestMarks(visibleRows) {
      bestColumns.forEach(function (col) {
        allRows.forEach(function (row) {
          var cell = row.cells[col.index];
          if (cell) cell.classList.remove(col.className);
        });

        if (visibleRows.length < 2) return;
        var values = visibleRows.map(function (row) {
          var cell = row.cells[col.index];
          return cell ? parseFloat(cell.textContent.replace(/,/g, '')) : NaN;
        });
        var best = col.dir === 'asc' ? Math.min.apply(null, values) : Math.max.apply(null, values);
        if (!isFinite(best)) return;
        visibleRows.forEach(function (row, i) {
          if (values[i] === best) row.cells[col.index].classList.add(col.className);
        });
      });
    }

    function refresh() {
      var ordered;
      if (sortState) {
        ordered = allRows.slice().sort(function (a, b) {
          var va = parseFloat(a.cells[sortState.col].textContent.replace(/,/g, '')) || 0;
          var vb = parseFloat(b.cells[sortState.col].textContent.replace(/,/g, '')) || 0;
          return sortState.dir === 'asc' ? va - vb : vb - va;
        });
      } else {
        ordered = defaultOrder.slice();
      }
      ordered.forEach(function (row) { tbody.appendChild(row); });

      table.classList.toggle('is-ranked', !!sortState);
      var visible = 0;
      var visibleRows = [];
      ordered.forEach(function (row) {
        var show = !activeFilter || agentOf(row) === activeFilter;
        row.style.display = show ? '' : 'none';
        if (show) {
          visible++;
          visibleRows.push(row);
          row.classList.toggle('is-even', visible % 2 === 0);
          var rankCell = row.cells[0];
          rankCell.textContent = sortState ? visible : '';
          rankCell.className = 'rank-cell' + (sortState && visible <= 3 ? ' rank-' + visible : '');
        }
      });
      updateBestMarks(visibleRows);
    }

    // Sortable column headers
    table.querySelectorAll('th[data-sort]').forEach(function (th) {
      th.addEventListener('click', function () {
        var col = parseInt(th.getAttribute('data-col'), 10);
        if (sortState && sortState.col === col) {
          sortState.dir = sortState.dir === 'asc' ? 'desc' : 'asc';
        } else {
          sortState = { col: col, dir: th.getAttribute('data-sort') };
        }
        table.querySelectorAll('th[data-sort]').forEach(function (h) {
          h.classList.remove('sorted-asc', 'sorted-desc');
        });
        th.classList.add(sortState.dir === 'asc' ? 'sorted-asc' : 'sorted-desc');
        resetBtn.style.display = '';
        refresh();
      });
    });

    // Filter chips built from the values in the agent column
    var agents = [];
    allRows.forEach(function (row) {
      var a = agentOf(row);
      if (a && agents.indexOf(a) === -1) agents.push(a);
    });

    var controls = document.createElement('div');
    controls.className = 'table-controls';
    var label = document.createElement('span');
    label.className = 'table-controls-label';
    label.textContent = 'Agents:';
    controls.appendChild(label);

    function makeChip(text, value) {
      var chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'filter-chip' + (value === null ? ' is-active' : '');
      chip.textContent = text;
      chip.addEventListener('click', function () {
        activeFilter = value;
        controls.querySelectorAll('.filter-chip').forEach(function (c) {
          c.classList.remove('is-active');
        });
        chip.classList.add('is-active');
        refresh();
      });
      controls.appendChild(chip);
    }
    makeChip('All', null);
    agents.forEach(function (a) { makeChip(a, a); });

    var resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.className = 'sort-reset';
    resetBtn.textContent = 'Reset order';
    resetBtn.style.display = 'none';
    resetBtn.addEventListener('click', function () {
      sortState = null;
      table.querySelectorAll('th[data-sort]').forEach(function (h) {
        h.classList.remove('sorted-asc', 'sorted-desc');
      });
      resetBtn.style.display = 'none';
      refresh();
    });
    controls.appendChild(resetBtn);

    var wrapper = table.closest('.benchmark-table-wrapper');
    wrapper.parentNode.insertBefore(controls, wrapper);

    refresh();
  });

  // --- Download total ---
  // Downloads on Hugging Face (dataset + model zoo, public API) plus the downloads
  // counted on the earlier download page. Shown only if both requests succeed.
  var DOWNLOADS_BEFORE = 812;
  // Requests of the online visualizer that Hugging Face counted as dataset downloads in December 2026.
  var NOT_DOWNLOADS = 500;
  var HF_REPOS = ['datasets/cisl-hf/CooperScene', 'models/cisl-hf/CooperScene'];
  var downloadTotalEl = document.querySelector('[data-download-total]');
  if (downloadTotalEl) {
    Promise.all(HF_REPOS.map(function (repo) {
      return fetch('https://huggingface.co/api/' + repo + '?expand[]=downloadsAllTime')
        .then(function (res) { return res.json(); })
        .then(function (data) { return data.downloadsAllTime; });
    })).then(function (counts) {
      var total = DOWNLOADS_BEFORE - NOT_DOWNLOADS;
      for (var i = 0; i < counts.length; i++) {
        if (typeof counts[i] !== 'number') return;
        total += counts[i];
      }
      downloadTotalEl.textContent = total.toLocaleString() + ' downloads';
      (downloadTotalEl.closest('[data-download-total-line]') || downloadTotalEl).hidden = false;
    }).catch(function () { /* leave the line hidden */ });
  }

  // --- Copy BibTeX ---
  var copyBtns = document.querySelectorAll('.copy-btn');
  copyBtns.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var pre = btn.closest('.bibtex-block').querySelector('pre');
      navigator.clipboard.writeText(pre.textContent).then(function () {
        btn.textContent = 'Copied!';
        setTimeout(function () {
          btn.textContent = 'Copy';
        }, 2000);
      });
    });
  });

});

// --- Opening video: load the right variant for the screen width ---
// Desktop plays the full montage; narrow screens play the left/right
// halves stacked vertically. Sources live in data-src so only the
// variant in use is downloaded.
(function () {
  var mq = window.matchMedia('(max-width: 900px)');

  function activate(narrow) {
    var sel = narrow ? '.video-mobile video' : '.hero-bg-video';
    document.querySelectorAll(sel).forEach(function (v) {
      if (v.dataset.src && !v.getAttribute('src')) {
        v.src = v.dataset.src;
      }
      if (v.play) v.play().catch(function () {});
    });
  }

  activate(mq.matches);
  var onChange = function (e) { activate(e.matches); };
  if (mq.addEventListener) mq.addEventListener('change', onChange);
  else mq.addListener(onChange);
})();

// --- Opening video: fade out as the user scrolls past it ---
(function () {
  var layer = document.querySelector('.video-layer');
  if (!layer) return;

  function onScroll() {
    var range = layer.offsetHeight * 0.8;
    var progress = range > 0 ? Math.min(Math.max(window.scrollY / range, 0), 1) : 1;
    layer.style.opacity = String(1 - progress);
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
})();
