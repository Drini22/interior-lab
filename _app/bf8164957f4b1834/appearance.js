// Run before the stylesheets so a saved preference also applies to the first paint.
(() => {
  const key = 'interior-lab-theme';
  const system = matchMedia('(prefers-color-scheme: dark)');
  const valid = (value) => value === 'dark' || value === 'light';
  let preference;
  try {
    preference = localStorage.getItem(key);
  } catch {}
  function apply() {
    const mode = valid(preference) ? preference : system.matches ? 'dark' : 'light';
    const root = document.documentElement;
    const changed = root.dataset.theme !== mode;
    root.dataset.theme = mode;
    document.querySelector('meta[name="theme-color"]').content = mode === 'dark' ? '#111a1b' : '#f2f5f2';
    const control = document.getElementById('theme-switch');
    if (control) control.checked = mode === 'dark';
    if (changed) document.dispatchEvent(new Event('appearancechange'));
  }
  apply();
  system.addEventListener('change', apply);
  window.addEventListener('storage', (event) => {
    if (event.key === key || event.key === null) {
      preference = event.newValue;
      apply();
    }
  });
  document.addEventListener(
    'DOMContentLoaded',
    () => {
      const control = document.getElementById('theme-switch');
      apply();
      control.addEventListener('change', () => {
        preference = control.checked ? 'dark' : 'light';
        try {
          localStorage.setItem(key, preference);
        } catch {}
        apply();
      });
    },
    { once: true },
  );
})();
