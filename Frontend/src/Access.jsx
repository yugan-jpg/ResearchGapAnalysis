import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { getSession, signIn, signOut } from './services/apiClient';

const themeKey = 'research-plus-theme';
const guestKey = 'research-plus-guest';

function readStorage(storage, key) {
  try { return window[storage].getItem(key); }
  catch { return null; }
}

function rememberGuest(enabled) {
  try {
    if (enabled) window.sessionStorage.setItem(guestKey, 'true');
    else window.sessionStorage.removeItem(guestKey);
  } catch { /* The current tab can still enter guest mode. */ }
}

function ThemeToggle({ theme, onToggle }) {
  const dark = theme === 'dark';
  return <button type="button" className="theme-toggle" onClick={onToggle}
    aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
    title={dark ? 'Switch to light mode' : 'Switch to dark mode'}>
    <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {dark ? <><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42m0-14.14-1.42 1.42m-11.3 11.3-1.42 1.42"/></>
        : <path d="M20.8 15.1A9.2 9.2 0 0 1 8.9 3.2a9.2 9.2 0 1 0 11.9 11.9Z"/>}
    </svg>
  </button>;
}

function Login({ themeControl, checking, sessionError, onSignIn, onGuest }) {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [visible, setVisible] = useState(false);
  const [invalid, setInvalid] = useState({});
  const [error, setError] = useState('');
  const [signingIn, setSigningIn] = useState(false);
  const emailInput = useRef(null);
  const passwordInput = useRef(null);

  async function submit(event) {
    event.preventDefault();
    if (checking || signingIn) return;
    const fields = {
      email: !emailInput.current.validity.valid,
      password: !passwordInput.current.validity.valid,
    };
    setInvalid(fields);
    if (fields.email || fields.password) {
      (fields.email ? emailInput : passwordInput).current.focus();
      return;
    }
    setError('');
    setSigningIn(true);
    try {
      await signIn(email.trim(), password);
      onSignIn();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setSigningIn(false);
    }
  }

  const formError = error || sessionError;
  return <div className="login-shell">
    <header className="masthead login-masthead">{themeControl}</header>
    <main className="login-main">
      <section className="surface login-card" aria-labelledby="login-title">
        <div className="login-brand">
          <svg className="login-brand-icon" viewBox="0 0 48 48" aria-hidden="true">
            <circle cx="20" cy="20" r="15.5" fill="none" stroke="currentColor" strokeWidth="2.4"/>
            <path d="m31.25 31.25 9.5 9.5" stroke="currentColor" strokeWidth="3.9" strokeLinecap="round"/>
            <text x="20" y="25.5" fill="currentColor" fontSize="17" textAnchor="middle">R+</text>
          </svg>
          <span className="login-wordmark">Research<span className="login-plus">+</span></span>
        </div>
        <h1 id="login-title">Sign in to continue your research workflow.</h1>
        <form className="login-form" noValidate onSubmit={submit}>
          <div className="login-field">
            <label htmlFor="login-email">Email address</label>
            <div className="login-input">
              <svg className="login-input-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <rect x="3" y="5" width="18" height="14" rx="2"/><path d="m4 7 8 6 8-6"/>
              </svg>
              <input id="login-email" name="email" ref={emailInput} type="email" autoComplete="username" maxLength={254}
                placeholder="Enter your email" value={email} required aria-invalid={invalid.email || undefined}
                aria-describedby={invalid.email ? 'login-email-error' : undefined}
                onChange={(event) => { setEmail(event.target.value); setInvalid({ ...invalid, email: false }); setError(''); }} />
            </div>
            {invalid.email && <small id="login-email-error" role="alert">Enter a valid email address.</small>}
          </div>
          <div className="login-field">
            <label htmlFor="login-password">Password</label>
            <div className="login-input password-field">
              <svg className="login-input-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>
              </svg>
              <input id="login-password" name="password" ref={passwordInput} type={visible ? 'text' : 'password'}
                autoComplete="current-password" maxLength={256} placeholder="Enter your password" value={password} required
                aria-invalid={invalid.password || undefined} aria-describedby={invalid.password ? 'login-password-error' : undefined}
                onChange={(event) => { setPassword(event.target.value); setInvalid({ ...invalid, password: false }); setError(''); }} />
              <button type="button" className="password-toggle" onClick={() => setVisible(!visible)}
                aria-label={visible ? 'Hide password' : 'Show password'} title={visible ? 'Hide password' : 'Show password'}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
                  strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  {visible ? <path d="m3 3 18 18M10 5.2a10 10 0 0 1 2-.2c6 0 10 7 10 7a17 17 0 0 1-3 3.7M6.2 6.8A19 19 0 0 0 2 12s4 7 10 7a9 9 0 0 0 4.2-1.1"/>
                    : <><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/></>}
                </svg>
              </button>
            </div>
            {invalid.password && <small id="login-password-error" role="alert">Enter your password.</small>}
          </div>
          {formError && <p className="notice notice--error login-error" role="alert">{formError}</p>}
          <button type="submit" className="button button--primary" disabled={checking || signingIn}>
            {signingIn ? 'Signing in…' : checking ? 'Checking session…' : 'Sign in'}
          </button>
        </form>
        <button type="button" className="button button--secondary login-guest" disabled={signingIn} onClick={onGuest}>
          Continue as Guest
        </button>
      </section>
    </main>
  </div>;
}

export function Access({ Workspace }) {
  const [theme, setTheme] = useState(() => readStorage('localStorage', themeKey) === 'dark' ? 'dark' : 'light');
  const [mode, setMode] = useState(() => readStorage('sessionStorage', guestKey) ? 'guest' : 'checking');
  const [sessionError, setSessionError] = useState('');
  const [signingOut, setSigningOut] = useState(false);

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { window.localStorage.setItem(themeKey, theme); } catch { /* Current theme still applies. */ }
  }, [theme]);

  useEffect(() => {
    if (mode !== 'checking') return;
    const controller = new AbortController();
    getSession(controller.signal).then(({ email }) => {
      if (!controller.signal.aborted) setMode(email ? 'member' : 'login');
    }).catch((error) => {
      if (controller.signal.aborted) return;
      setSessionError(error.message);
      setMode('login');
    });
    return () => controller.abort();
  }, [mode]);

  function enter(nextMode) {
    rememberGuest(nextMode === 'guest');
    setSessionError('');
    setMode(nextMode);
  }

  async function exit() {
    if (mode === 'guest') { enter('login'); return; }
    setSessionError('');
    setSigningOut(true);
    try {
      await signOut();
      enter('login');
    } catch (error) {
      setSessionError(error.message);
    } finally {
      setSigningOut(false);
    }
  }

  const themeControl = <ThemeToggle theme={theme} onToggle={() => setTheme((current) => current === 'dark' ? 'light' : 'dark')} />;
  if (mode === 'checking' || mode === 'login') {
    return <Login themeControl={themeControl} checking={mode === 'checking'} sessionError={sessionError}
      onSignIn={() => enter('member')} onGuest={() => enter('guest')} />;
  }
  const controls = <div className="masthead-controls">
    <button className="masthead-session" type="button" onClick={exit} disabled={signingOut}>
      {mode === 'guest' ? 'Sign in' : signingOut ? 'Logging out…' : 'Log out'}
    </button>
    {themeControl}
  </div>;
  return <Workspace accessControls={controls} accessError={sessionError} />;
}
