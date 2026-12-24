#!/usr/bin/env python3
import datetime
import hashlib
import re
import xml.etree.ElementTree as ET
from sitegen import ROOT, escape, gallery_name, load, read, sync_assets

BASE_URL = "https://xwcv.github.io/"
NAV_ITEMS = {
    "en": [("home", "HOME", "index.html"), ("pubs", "PUBLICATIONS", "pubs.html"), ("projects", "PROJECTS", "projs.html"), ("group", "GROUP", "group.html")],
    "cn": [("home", "主  页", "index_cn.html"), ("pubs", "论  文", "pubs_cn.html"), ("projects", "项  目", "projs_cn.html"), ("group", "团  队", "group_cn.html")],
}
THEME_ICONS = '<svg class="icon-moon" viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg><svg class="icon-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>'


def language(path):
    return "cn" if path.endswith("_cn.html") else "en"


def counterpart(path):
    if path == "index.html":
        return "index_cn.html"
    if path == "index_cn.html":
        return "index.html"
    if path.endswith("_cn.html"):
        return path[:-8] + ".html"
    if path.endswith(".html"):
        return path[:-5] + "_cn.html"
    raise ValueError(path)


def canonical(path):
    return BASE_URL if path == "index.html" else BASE_URL + path


def page_context(path):
    lang = language(path)
    prefix = "/" if path == "404.html" else ""
    active = "home" if path.startswith("index") else "pubs" if path.startswith("pubs") else "projects" if path.startswith("projs") else "group" if path.startswith("group") else None
    other = counterpart(path) if path != "404.html" else "index_cn.html"
    return lang, prefix, active, prefix + other


def render_nav(lang, prefix, active, lang_href):
    items = []
    for key, label, href in NAV_ITEMS[lang]:
        current = key == active
        attrs = ' class="active" aria-current="page"' if current else ""
        items.append('<a' + attrs + ' href="' + prefix + href + '">' + label + '</a>')
    other_lang = "en" if lang == "cn" else "zh"
    label = "English" if lang == "cn" else "中文"
    items.append('<a class="lang" data-lang-switch href="' + lang_href + '" lang="' + other_lang + '">' + label + '</a>')
    toggle_label = "切换深色模式" if lang == "cn" else "Toggle dark mode"
    items.append('<button class="theme-toggle" type="button" aria-label="' + toggle_label + '" title="' + toggle_label + '">' + THEME_ICONS + '</button>')
    aria = "主导航" if lang == "cn" else "Main navigation"
    return '<nav class="topnav" aria-label="' + aria + '"><div class="container">' + "".join(items) + '</div></nav>'


def update_project_meta(source, papers, projects, lang):
    names = [gallery_name(project, papers) for project in projects]
    joined = ", ".join(names[:-1]) + ", and " + names[-1]
    if lang == "cn":
        description = "王兴刚教授团队的开源科研项目，涵盖计算机视觉、机器人、自动驾驶与人工智能，包括" + "、".join(names) + "。"
        keywords = "王兴刚 项目, 计算机视觉, 机器人, 自动驾驶, " + ", ".join(names)
    else:
        description = "Open-source research projects by Professor Xinggang Wang's group in computer vision, robotics, autonomous driving, and artificial intelligence, including " + joined + "."
        keywords = "Xinggang Wang projects, computer vision projects, robotics, autonomous driving, world action model, vision-language model, " + ", ".join(names)
    source = re.sub(r'(<meta name="description" content=")[^"]*(")', r'\g<1>' + escape(description) + r'\g<2>', source, count=1)
    source = re.sub(r'(<meta name="keywords" content=")[^"]*(")', r'\g<1>' + escape(keywords) + r'\g<2>', source, count=1)
    return source


def build_sitemap(outputs):
    lastmods = {}
    if (ROOT / "sitemap.xml").exists():
        tree = ET.parse(ROOT / "sitemap.xml")
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        for node in tree.getroot().findall("s:url", ns):
            loc = node.findtext("s:loc", namespaces=ns)
            lastmods[loc] = node.findtext("s:lastmod", namespaces=ns) or datetime.date.today().isoformat()
    paths = set(outputs) | {"group.html", "group_cn.html"}
    urls = []
    for path in sorted(paths):
        if not path.endswith(".html") or path == "404.html":
            continue
        urls.append((canonical(path), path))
    today = datetime.date.today().isoformat()
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for loc, path in urls:
        frequency = "weekly" if path.startswith(("pubs", "projs")) else "monthly"
        priority = "1.0" if path == "index.html" else "0.9" if path == "index_cn.html" else "0.8" if frequency == "weekly" else "0.7"
        lines += ['  <url>', '    <loc>' + loc + '</loc>', '    <lastmod>' + lastmods.get(loc, today) + '</lastmod>', '    <changefreq>' + frequency + '</changefreq>', '    <priority>' + priority + '</priority>', '  </url>']
    lines.append('</urlset>')
    return "\n".join(lines) + "\n"


IMPACT_GROUPS = [
    ("Product & model integrations", "产品与模型集成",
     "Publicly documented use in a released product or model.", "面向公开发布的产品或模型，有具体组件采用证据。"),
    ("Engineering & research applications", "工程与科研应用",
     "Documented integrations in developer tools, model libraries, reference pipelines and independent scientific studies.", "涵盖开发者工具、模型库、参考工程方案及独立科研应用。"),
    ("Clinical translation", "临床转化",
     "Clinical studies and documented integration into medical platforms.", "临床研究及医疗平台集成案例。"),
    ("Industry research collaborations", "产业联合研发",
     "Joint research projects and publicly released code.", "联合研发项目与公开代码。"),
    ("Patent references", "专利技术参考",
     "Technical references in granted patents and published patent applications.", "授权专利及公开专利申请中的技术参考。"),
    ("Textbooks & course materials", "教材与课程讲义",
     "Published textbooks, lecture notes and official university teaching resources that explain or teach the research.", "教材、课程讲义及高校官方教学资源中对研究成果的讲解或教学实践。"),
]


# Editorial highlights point to full source-linked cards, never duplicate the claims.
IMPACT_HIGHLIGHTS = [
    ("Google DeepMind · AlphaFold 2", "AlphaFold 2", "Nature 2021 · CCNet", "Nature 2021 · CCNet", "Cross-disciplinary adoption", "跨学科成果采用"),
    ("Google Cloud · Vertex AI", "Google Cloud", "Vertex AI · ByteTrack", "Vertex AI · ByteTrack", "Official cloud model catalogue", "官方云平台模型目录"),
    ("Huawei Ascend · Driving SDK", "Huawei Ascend", "Ascend 950 · MapTRv2", "昇腾 950 · MapTRv2", "Five adapted driving models", "五项驾驶模型官方适配"),
    ("Microsoft Research · Tongji University", "Microsoft Research", "LLM2CLIP · EVA-02", "LLM2CLIP · EVA-02", "AAAI 2026 Outstanding Paper", "AAAI 2026 杰出论文奖"),
]


def impact_id(case):
    # Match the evidence register's stable project/organization identity.
    return "case-" + hashlib.sha256((case["project"] + "|" + case["org"]).encode()).hexdigest()[:12]


def render_industry(source, lang, cases):
    """Regenerate bilingual evidence cards and editorial index from one data source."""
    cn = lang == "cn"
    title_idx = 1 if cn else 0
    description_idx = 3 if cn else 2
    grouped = [[case for case in cases if case["group"] == i] for i in range(len(IMPACT_GROUPS))]
    lines = ['<div class="impact-overview"><div class="impact-total"><strong>' + str(len(cases)) +
             '</strong><span>' + ("公开证据案例" if cn else "Documented cases") + '</span></div>',
             '<div class="impact-stats" aria-label="' + ("按证据分类" if cn else "Browse by evidence type") + '">']
    for i, group in enumerate(IMPACT_GROUPS):
        lines.append(f'<a href="#impact-{i}"><strong>{len(grouped[i])}</strong><span>{escape(group[title_idx])}</span></a>')
    lines.extend(['</div></div>', '</header>'])
    featured = {case["org"]: case for case in cases}
    available = [h for h in IMPACT_HIGHLIGHTS if h[0] in featured]
    if available:
        lines.append('<aside class="impact-featured" aria-label="' + ("重点案例" if cn else "Selected highlights") + '"><div class="impact-featured-label">' +
                     ("重点案例" if cn else "SELECTED HIGHLIGHTS") + '</div><div class="impact-featured-grid">')
        for org, label, en, zh, desc_en, desc_zh in available:
            lines.append('<a class="impact-feature" href="#' + impact_id(featured[org]) + '"><span>' +
                         escape(label) + '</span><strong>' + escape(zh if cn else en) +
                         '</strong><small>' + escape(desc_zh if cn else desc_en) + ' <span aria-hidden="true">↘</span></small></a>')
        lines.append('</div></aside>')
    for i, group in enumerate(IMPACT_GROUPS):
        lines.append(f'<section class="impact-section" id="impact-{i}" aria-labelledby="impact-heading-{i}"><div class="impact-section-head"><h2 id="impact-heading-{i}">{escape(group[title_idx])}</h2><span>{len(grouped[i])}</span></div><p>{escape(group[description_idx])}</p><div class="impact-grid">')
        for case in grouped[i]:
            media = case.get("media", {})
            visual = ''
            if media.get("src"):
                alt = escape(media["zh" if cn else "en"])
                visual = ('<figure class="impact-media"><a href="' + escape(media["src"]) +
                          '" target="_blank" rel="noopener" aria-label="' + ("查看原研究图" if cn else "View research figure") +
                          ': ' + alt + '"><img src="' + escape(media["src"]) +
                          '" alt="' + alt + '" loading="lazy" decoding="async"></a><figcaption>' +
                          ("原研究图 ↗" if cn else "Research figure ↗") + '</figcaption></figure>')
            elif media.get("headline"):
                visual = ('<div class="impact-evidence-visual"><strong>' +
                          escape(media["headline"]) + '</strong><span>' + escape(media["sub"]) + '</span></div>')
            lines.extend([
                '<article class="impact-card">',
                '<div class="impact-card-heading" id="' + impact_id(case) + '">',
                '<div class="impact-card-title"><h3>' + escape(case["org"]) + '</h3>',
                '<div class="impact-project">' + escape(case["project"]) + '</div>',
                '<span class="impact-venue">' + escape(case["venue"]) + '</span></div>',
                visual, '</div>',
                '<p>' + escape(case["zh" if cn else "en"]) + '</p>',
                '<div class="impact-links"><span class="impact-source-label">' + ("来源证据" if cn else "Evidence") +
                '</span>' + ''.join('<a href="' + escape(link[2]) + '">' + escape(link[title_idx]) + ' <span aria-hidden="true">↗</span></a>' for link in case["sources"]) + '</div>',
                '</article>',
            ])
        lines.append('</div></section>')
    pattern = r'<!-- IMPACT:START -->.*?<!-- IMPACT:END -->'
    replacement = '<!-- IMPACT:START -->\n' + '\n'.join(lines) + '\n<!-- IMPACT:END -->'
    result, count = re.subn(pattern, lambda _: replacement, source, flags=re.S)
    if count != 1:
        raise ValueError("industry page must have one content region")
    return result


def sync_chrome_and_sitemap(outputs, config, papers, projects):
    outputs.setdefault("group.html", read("group.html"))
    outputs.setdefault("group_cn.html", read("group_cn.html"))
    outputs.setdefault("404.html", read("404.html"))
    cases = load("industry.json")
    for path in ("impact.html", "impact_cn.html"):
        outputs[path] = render_industry(read(path), language(path), cases)
    for path in list(outputs):
        if not path.endswith(".html"):
            continue
        lang, prefix, active, lang_href = page_context(path)
        source = sync_assets(outputs[path], config)
        source = re.sub(r'<nav class="topnav".*?</nav>', render_nav(lang, prefix, active, lang_href), source, count=1, flags=re.S)
        if path in ("projs.html", "projs_cn.html"):
            source = update_project_meta(source, papers, projects, lang)
        outputs[path] = source
    outputs["sitemap.xml"] = build_sitemap(outputs)
    return outputs

