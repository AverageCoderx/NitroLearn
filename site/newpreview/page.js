(() => {
  const $ = (s) => document.querySelector(s);
  const header = $('header'),
    menu = $('#menu'),
    story = $('#story');
  const beats = [...document.querySelectorAll('.beat')];
  const links = [...document.querySelectorAll('nav a[href^="#"]')];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const narrow = matchMedia($('#art source').media);
  const scene = { position: 0, x: 0, y: 0 };
  let index, queued, height, features, install;
  const art = $('#art'),
    profile = $('#profile');
  let profileTop, profileHeight;

  // The feature shortcut should land on the actual list.
  $('#training .actions a').addEventListener('click', () => {
    $('.feats').open = true;
  });
  function setMenu(open) {
    header.classList.toggle('menu-open', open);
    menu.setAttribute('aria-expanded', open);
  }
  menu.onclick = (e) => {
    const open = !header.classList.contains('menu-open');
    setMenu(open);
    if (open && e.detail === 0) links[0].focus();
  };
  document.addEventListener('focusin', (e) => {
    if (!header.contains(e.target)) setMenu(false);
  });
  document.addEventListener('click', (e) => {
    if (!menu.contains(e.target)) setMenu(false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && header.classList.contains('menu-open')) {
      setMenu(false);
      menu.focus();
    }
  });
  function go(step) {
    beats[(index + step + beats.length) % beats.length].scrollIntoView();
  }
  $('.control button').onclick = () => go(-1);
  $('.control button:last-child').onclick = () => go(1);
  const choices = document.querySelectorAll('.choices button');
  choices.forEach(
    (option) =>
      (option.onclick = () =>
        choices.forEach((button) => {
          button.setAttribute('aria-expanded', option === button);
          document.getElementById(button.getAttribute('aria-controls')).hidden = option !== button;
        }))
  );

  function update() {
    queued = false;
    const pos = Math.max(0, Math.min(2, scrollY / height));
    const next = Math.round(pos);
    if (next !== index) {
      index = next;
      $('#current').textContent = '0' + (index + 1);
      $('.scroll').href = ['#training', '#viewer', '#features'][index];
    }
    // Limit text travel independently of screen height so it clears the controls.
    const travel = reduced.matches ? 0 : height < 550 ? 18 : narrow.matches ? 34 : 76;
    beats.forEach((el, i) => {
      el.style.setProperty('--shift', (pos - i) * (height - travel) + 'px');
      el.classList.toggle('inactive', i !== index);
    });
    $('.meter').style.setProperty('--progress', (1 + pos) / 3);
    header.classList.toggle('solid', scrollY > 36);
    const active = scrollY + 120 >= install ? 2 : scrollY + 120 >= features ? 1 : 0;
    links.forEach((link, i) => {
      if (i === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
    art.dataset.frame = index;
    scene.position = pos;
    const fromBottom = scrollY + innerHeight - profileTop;
    scene.profile = scrollY >= features && fromBottom > 0 && scrollY < profileTop + profileHeight;
    scene.approach = Math.min(1, Math.max(0, fromBottom / (innerHeight * 0.53)));
    scene.visible = (scrollY < features || scene.profile) && !document.hidden;
    scene.draw?.();
  }
  // Keyboard focus can visit links in the next chapter before scrolling there.
  story.addEventListener('focusin', (e) => {
    const beat = e.target.closest('.beat');
    if (beat && beat.classList.contains('inactive')) beat.scrollIntoView({ behavior: 'instant' });
  });
  function resize() {
    height = story.offsetHeight / 3;
    features = $('#features').offsetTop;
    install = $('#install').offsetTop;
    profileTop = profile.getBoundingClientRect().top + scrollY;
    profileHeight = profile.offsetHeight;
    scene.mobile = narrow.matches;
    scene.resized = true;
    update();
  }
  new ResizeObserver(resize).observe(document.body);
  addEventListener('resize', resize);
  document.addEventListener('visibilitychange', update);
  addEventListener(
    'scroll',
    () => {
      if (!queued) requestAnimationFrame(update);
      queued = true;
    },
    { passive: true }
  );
  addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'mouse' || !scene.visible) return;
    scene.x = e.clientX / innerWidth - 0.5;
    scene.y = e.clientY / innerHeight - 0.5;
    scene.draw?.();
  });
  resize();

  const reveal = new IntersectionObserver(
    (entries) =>
      entries.forEach(({ isIntersecting, target }) => {
        if (isIntersecting) {
          target.classList.remove('pending');
          reveal.unobserve(target);
        }
      }),
    { rootMargin: '0px 0px -6% 0px' }
  );
  document.querySelectorAll('.lead,.showcase,#catalog,.platforms,.facts').forEach((el) => {
    el.classList.add('reveal', 'pending');
    reveal.observe(el);
  });

  function posters() {
    if (art.querySelectorAll('picture').length > 1) return;
    for (const name of ['assembly', 'pitch']) {
      const picture = document.createElement('picture');
      picture.innerHTML = `<source media="${narrow.media}" srcset="${name}-portrait.webp"><img src="${name}.webp" alt="">`;
      art.querySelector('picture:last-of-type').after(picture);
    }
  }

  // Keep the poster on screen through shader compilation and on unsupported devices.
  function load(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = src;
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    });
  }
  let started = false;
  async function motion() {
    art.classList.toggle('still', reduced.matches);
    profile.classList.toggle('still', reduced.matches);
    scene.paused = reduced.matches;
    if (reduced.matches) {
      posters();
      update();
      return;
    }
    if (started) return resize();
    started = true;
    const canvas = document.createElement('canvas');
    try {
      const gl = canvas.getContext('webgl2', { alpha: true, antialias: true });
      if (!gl) return posters();
      await Promise.all([load('three.min.js'), load('track.js')]);
      createTrack(THREE, scene, art, profile, canvas, gl);
      canvas.addEventListener('webglcontextlost', posters);
      resize();
    } catch (error) {
      posters();
      console.warn('Using static artwork', error);
    }
  }
  reduced.addEventListener('change', motion);
  addEventListener('load', motion, { once: true });
})();
