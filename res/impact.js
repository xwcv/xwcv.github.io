/* Progressive search and work filters for both localized Research Impact pages. */
(function () {
    'use strict';
    const cards = Array.from(document.querySelectorAll('.impact-card'));
    if (!cards.length) return;
    const zh = /^zh/i.test(document.documentElement.lang || '');
    const local = (en, cn) => zh ? cn : en;
    const sections = Array.from(document.querySelectorAll('.impact-section'));
    const featured = document.querySelector('.impact-featured');
    const normalize = text => text.normalize('NFKC').toLowerCase();
    const records = cards.map(card => {
        const title = card.querySelector('.impact-project');
        const works = title.textContent.split(' · ').map(name => name.trim()).filter(Boolean);
        const links = Array.from(card.querySelectorAll('a[href]'), a => a.getAttribute('href')).join(' ');
        return {card, title, works, haystack: normalize(card.textContent + ' ' + links)};
    });
    const totals = new Map();
    records.forEach(({works}) => new Set(works).forEach(work => totals.set(work, (totals.get(work) || 0) + 1)));
    const workList = [...totals.keys()].sort((a, b) => totals.get(b) - totals.get(a) || a.localeCompare(b, 'en'));
    const initial = new URLSearchParams(location.search);
    let active = totals.has(initial.get('work')) ? initial.get('work') : null;
    const panel = document.createElement('div');
    panel.className = 'impact-filter';
    panel.id = 'impact-filter';
    panel.setAttribute('role', 'search');
    panel.setAttribute('aria-label', local('Search research impact', '搜索科研影响力'));
    panel.innerHTML = '<div class="pubs-search"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><line x1="16.5" y1="16.5" x2="21" y2="21"/></svg><input type="search" id="impact-search" autocomplete="off"><span class="pubs-search-count" aria-live="polite" aria-atomic="true"></span><button type="button" class="impact-reset" hidden></button></div><p class="impact-filter-label"></p><div class="proj-tags" role="group"></div>';
    const input = panel.querySelector('input');
    const count = panel.querySelector('.pubs-search-count');
    const reset = panel.querySelector('.impact-reset');
    const row = panel.querySelector('.proj-tags');
    input.placeholder = local('Search works, organizations, keywords… ( / )', '搜索工作、机构、关键词… ( / )');
    input.setAttribute('aria-label', local('Search impact cases', '搜索影响案例'));
    input.value = initial.get('q') || '';
    reset.textContent = local('Clear', '清空');
    panel.querySelector('.impact-filter-label').textContent = local('Filter by research work', '按研究工作筛选');
    row.setAttribute('aria-label', local('Filter by research work', '按研究工作筛选'));
    const empty = document.createElement('p');
    empty.className = 'pubs-no-results impact-empty';
    empty.textContent = local('No matching cases. Try another work or keyword.', '没有匹配案例，请尝试其他工作或关键词。');
    empty.hidden = true;
    sections[0].before(panel, empty);

    // Separate exact work names (including joint cards); never use substring matching for tags.
    const chips = new Map();
    function addChip(work) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'proj-tag';
        b.append(document.createTextNode(work || local('All', '全部')));
        const n = document.createElement('span');
        n.className = 'proj-tag-n';
        n.textContent = work ? totals.get(work) : cards.length;
        n.setAttribute('aria-hidden', 'true');
        b.append(n);
        b.setAttribute('aria-label', (work || local('All works', '全部工作')) + ' (' + n.textContent + ')');
        b.addEventListener('click', () => {
            if (!work) { active = null; input.value = ''; }
            else active = active === work ? null : work;
            apply();
        });
        row.append(b);
        chips.set(work, b);
    }
    addChip(null);
    workList.forEach(addChip);

    const workButtons = [];
    records.forEach(({title, works}) => {
        title.replaceChildren();
        works.forEach((work, i) => {
            if (i) title.append(document.createTextNode(' · '));
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'impact-work';
            button.textContent = work;
            button.title = local('Filter cases by ' + work, '筛选 ' + work + ' 的所有案例');
            button.addEventListener('click', () => {
                active = active === work ? null : work;
                // Card selection intentionally starts a fresh work-only view.
                input.value = '';
                apply();
                const chip = chips.get(active);
                chip.focus({preventScroll:true});
                panel.scrollIntoView({block:'start'});
                chip.scrollIntoView({block:'nearest', inline:'nearest'});
            });
            title.append(button);
            workButtons.push({button, work});
        });
    });

    function syncURL() {
        const url = new URL(location.href);
        if (active) url.searchParams.set('work', active); else url.searchParams.delete('work');
        if (input.value.trim()) url.searchParams.set('q', input.value.trim()); else url.searchParams.delete('q');
        if (active || input.value.trim()) url.hash = '';
        history.replaceState(null, '', url);
        const langLink = document.querySelector('[data-lang-switch]');
        if (langLink) {
            const counterpart = new URL(langLink.href);
            if (active) counterpart.searchParams.set('work', active); else counterpart.searchParams.delete('work');
            if (input.value.trim()) counterpart.searchParams.set('q', input.value.trim()); else counterpart.searchParams.delete('q');
            langLink.href = counterpart.href;
        }
    }
    function apply(updateURL = true) {
        const terms = normalize(input.value.trim()).split(/\s+/u).filter(Boolean);
        const filtering = Boolean(active || terms.length);
        let shown = 0;
        records.forEach(({card, works, haystack}) => {
            const hit = (!active || works.includes(active)) && terms.every(term => haystack.includes(term));
            card.hidden = !hit;
            if (hit) shown++;
        });
        sections.forEach(section => {
            const hits = section.querySelectorAll('.impact-card:not([hidden])').length;
            section.hidden = !hits;
            // The shared site script uses reveal-on-scroll; filtering must not leave a moved section invisible.
            if (hits) section.classList.add('in');
            section.querySelector('.impact-section-head > span').textContent = hits;
            const stat = document.querySelector('.impact-stats a[href="#' + section.id + '"]');
            if (stat) {
                stat.querySelector('strong').textContent = hits;
                stat.setAttribute('aria-disabled', hits ? 'false' : 'true');
            }
        });
        if (featured) featured.hidden = filtering;
        chips.forEach((button, work) => {
            const on = work === active;
            button.classList.toggle('proj-tag-on', on);
            button.setAttribute('aria-pressed', String(on));
        });
        workButtons.forEach(({button, work}) => button.setAttribute('aria-pressed', String(work === active)));
        count.textContent = shown + ' / ' + cards.length;
        count.setAttribute('aria-label', local(shown + ' of ' + cards.length + ' cases', '显示 ' + shown + ' / ' + cards.length + ' 个案例'));
        reset.hidden = !filtering;
        empty.hidden = shown !== 0;
        if (updateURL) syncURL();
    }
    document.querySelectorAll('.impact-stats a').forEach(a => a.addEventListener('click', e => {
        if (a.getAttribute('aria-disabled') === 'true') e.preventDefault();
    }));
    input.addEventListener('input', () => apply());
    reset.addEventListener('click', () => { active = null; input.value = ''; apply(); input.focus(); });
    document.addEventListener('keydown', e => {
        if (e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return;
        const editable = ['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName) || document.activeElement?.isContentEditable;
        if (e.key === '/' && !editable) { e.preventDefault(); input.focus(); }
        else if (e.key === 'Escape' && panel.contains(document.activeElement)) {
            active = null; input.value = ''; apply(); input.focus();
        }
    });
    apply(false);
    if (active || input.value.trim()) syncURL();
})();
