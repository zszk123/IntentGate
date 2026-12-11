/* 全站统一顶栏:一份导航挂在所有页面上(在线客服 / 控制台 / 观测与成本 / RAG 评估 /
   知识库 / 飞轮待审 / 主题分布 / 分类器验收),聊天页与后台页之间双向可达。

   顶栏固定在页面顶部,自带样式、自己注入,不依赖宿主页的 CSS;整个文件包在 IIFE 里,
   只往 window 上挂 renderAdminNav / mountAdminNav 两个名字,免得和宿主页的 $ / el 撞名。
   模块入口都是各章原本的路径,导航只是把它们收到一处,不做跳转改写——文档里贴过的链接照样能用。 */
(function () {
  const NAV = [
    { href: "/", label: "在线客服" },
    { href: "/admin", label: "控制台" },
    { href: "/observability", label: "观测与成本" },
    { href: "/rag-eval", label: "RAG 评估" },
    { href: "/kb", label: "知识库" },
    { href: "/review", label: "飞轮待审" },
    { href: "/topics", label: "主题分布" },
    {
      href: "/acceptance", label: "分类器验收",
      children: [
        ["/acceptance", "验收总览"],
        ["/acceptance/eval", "评测详情"],
        ["/acceptance/data", "数据产物"],
        ["/acceptance/errors", "错例复核"],
      ],
    },
  ];

  const BAR_H = 56; // 顶栏高度,与 body padding-top 对齐

  // 深色科技风顶栏:深蓝黑毛玻璃底 + 蓝紫渐变品牌标,与浅色内容区形成层次
  // (注入的 <style> 追加在 head 末尾,晚于页面内联 <style>,同选择器下后写胜出)
  const CSS = `
  html, body { background-color: #f3f5fa; }
  body { padding-top: ${BAR_H}px; }
  /* 顶栏 */
  .mh-sitebar {
    position: fixed; top: 0; left: 0; right: 0; z-index: 200;
    height: ${BAR_H}px; box-sizing: border-box;
    display: flex; align-items: center; gap: 6px;
    padding: 0 18px;
    background: rgba(13, 18, 32, .88);
    backdrop-filter: saturate(160%) blur(12px);
    -webkit-backdrop-filter: saturate(160%) blur(12px);
    border-bottom: 1px solid rgba(96, 140, 255, .18);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
  }
  .mh-sitebar .brand {
    display: flex; align-items: center; gap: 9px; margin-right: 10px;
    font-weight: 700; font-size: 15px; color: #f4f7ff;
    text-decoration: none; white-space: nowrap;
  }
  .mh-sitebar .brand .logo {
    width: 26px; height: 26px; border-radius: 8px;
    background: linear-gradient(135deg, #2f6bff, #7c5cff);
    display: grid; place-items: center; color: #fff; font-size: 14px; font-weight: 800;
    box-shadow: 0 2px 10px rgba(47, 107, 255, .5);
  }
  .mh-sitebar nav { display: flex; align-items: center; gap: 2px; flex: 1; min-width: 0; overflow-x: auto; scrollbar-width: none; }
  .mh-sitebar nav::-webkit-scrollbar { display: none; }
  .mh-sitebar nav a {
    padding: 7px 12px; border-radius: 8px; font-size: 13px;
    color: #9aa7bf; text-decoration: none; white-space: nowrap;
    transition: background .15s, color .15s;
  }
  .mh-sitebar nav a:hover { background: rgba(255, 255, 255, .08); color: #eef2ff; }
  .mh-sitebar nav a.on { background: rgba(47, 107, 255, .28); color: #8fb4ff; font-weight: 600; }
  .mh-sitebar .sub {
    position: relative;
  }
  .mh-sitebar .sub .menu {
    display: none; position: absolute; top: calc(100% + 6px); left: 0;
    background: #141b2d; border: 1px solid rgba(96, 140, 255, .22); border-radius: 12px;
    box-shadow: 0 12px 32px rgba(2, 6, 16, .5); padding: 5px; min-width: 136px; z-index: 210;
  }
  .mh-sitebar .sub:hover .menu, .mh-sitebar .sub.open .menu { display: block; }
  .mh-sitebar .sub .menu a { display: block; padding: 7px 10px; border-radius: 8px; }
  .mh-sitebar .right { display: flex; align-items: center; gap: 8px; color: #6b7690; font-size: 12px; }
  .mh-sitebar .right .env-tag { padding: 3px 9px; border-radius: 999px; background: rgba(18, 183, 106, .15); color: #4ade8c; border: 1px solid rgba(18, 183, 106, .3); }
  @media (max-width: 640px) {
    .mh-sitebar { padding: 0 10px; gap: 2px; }
    .mh-sitebar .brand span.name { display: none; }
    .mh-sitebar nav a { padding: 7px 8px; font-size: 12px; }
  }
  /* 聊天页顶栏下方居中卡片留出呼吸感 */
  body.is-chat .app { margin-top: 18px; }
  `;

  function injectCss() {
    if (document.getElementById("mh-sitebar-css")) return;
    const s = document.createElement("style");
    s.id = "mh-sitebar-css";
    s.textContent = CSS;
    document.head.appendChild(s);
  }

  /** 当前路径归属哪个模块:精确命中优先,其次按前缀(/acceptance/eval 归 /acceptance)。 */
  function moduleOf(path) {
    return NAV.find((m) => m.href === path)
      || NAV.find((m) => m.href !== "/" && path.startsWith(m.href + "/"));
  }

  function link(href, label, on) {
    const a = document.createElement("a");
    a.href = href;
    if (on) a.className = "on";
    a.textContent = label;
    return a;
  }

  function renderAdminNav(active) {
    injectCss();
    const path = active || (location.pathname === "/" ? "/" : location.pathname.replace(/\/+$/, "") || "/");
    const bar = document.createElement("div");
    bar.className = "mh-sitebar";

    const brand = document.createElement("a");
    brand.className = "brand";
    brand.href = "/";
    brand.innerHTML = '<span class="logo">喵</span><span class="name">喵喵优选</span>';
    bar.appendChild(brand);

    const nav = document.createElement("nav");
    const mod = moduleOf(path);
    for (const m of NAV) {
      if (m.children) {
        const sub = document.createElement("div");
        sub.className = "sub" + (m === mod ? " open" : "");
        const head = document.createElement("a");
        head.href = m.href;
        if (m === mod) head.className = "on";
        head.textContent = m.label + " ▾";
        sub.appendChild(head);
        const menu = document.createElement("div");
        menu.className = "menu";
        for (const [href, label] of m.children) menu.appendChild(link(href, label, href === path));
        sub.appendChild(menu);
        nav.appendChild(sub);
      } else {
        nav.appendChild(link(m.href, m.label, m === mod));
      }
    }
    bar.appendChild(nav);

    const right = document.createElement("div");
    right.className = "right";
    right.innerHTML = '<span class="env-tag">local</span>';
    bar.appendChild(right);

    return bar;
  }

  /** 把全站顶栏挂到 body 最前面(固定定位,不影响宿主页布局);重复调用只挂一次。 */
  function mountAdminNav(active) {
    if (document.getElementById("mh-sitebar")) return;
    if (location.pathname === "/") document.body.classList.add("is-chat");
    const bar = renderAdminNav(active);
    bar.id = "mh-sitebar";
    document.body.insertBefore(bar, document.body.firstChild);
    return bar;
  }

  window.renderAdminNav = renderAdminNav;
  window.mountAdminNav = mountAdminNav;
})();
