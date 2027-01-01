"""
The speaker's own sign-in to xAI for the live voice session (src/live.py).

A live conversation opens a WebSocket to xAI's Voice Agent API with a short-lived client secret, minted here on one of
two credentials:

- the xAI subscription (SuperGrok / X Premium+) this device is signed in to. The sign-in is OAuth's device-code flow
  (RFC 8628) at auth.x.ai: `login` prints an address and a code, the owner approves it in a browser on any device, and
  the tokens are kept in ~/.local/state/raspidr/xai.json, for the owner only (0600). xAI registers no clients for
  others, so the speaker signs in as an existing public client (one without a secret): its id is a setting,
  RASPIDR_XAI_CLIENT_ID in .env, and is not kept in the code;
- the API key XAI_API_KEY (environment or .env), billed by the minute: when there is no sign-in or xAI refuses it.

Both mint at POST https://api.x.ai/v1/realtime/client_secrets as a plain bearer, and the session is
wss://api.x.ai/v1/realtime?model=… with the subprotocol `xai-client-secret.<secret>`.

The access token is short-lived and the refresh token replaces it; xAI gives a new refresh token with every renewal
and the old one is spent, so the answer of the token endpoint is stored before anything else.

Ported from Keryx (bridge/keryx_bridge/xai.py), stdlib only.

    python src/xai_auth.py login     sign in: prints the address and the code, waits for the approval
    python src/xai_auth.py status    whether signed in, until when the access token lasts, whether a key is set
    python src/xai_auth.py logout    forget the sign-in
    python src/xai_auth.py secret    mint a client secret: says by which credential and how fast

Settings (.env): RASPIDR_XAI_CLIENT_ID (needed for the subscription), and the optional RASPIDR_XAI_AUTH
(auto | subscription | api-key) and RASPIDR_LIVE_MODEL.
"""
import argparse
import base64
import contextlib
import fcntl
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ISSUER = "https://auth.x.ai"
SCOPE = "openid profile email offline_access grok-cli:access api:access"  # offline_access is the refresh token
API = "https://api.x.ai/v1"
MODEL = "grok-voice-latest"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
TIMEOUT = 10.0  # s for one answer of xAI
SECRET_SECONDS = 300  # the client secret only has to outlive the handshake
SKEW = 120  # s before its expiry that the access token is renewed
POLL = 5  # s between two questions of a sign-in under way unless xAI names another
CODE_LASTS = 600  # s a sign-in's code is good for, unless xAI says
STALE = (400, 401, 403)  # how the mint answers a token it no longer takes
LOGIN = "run `python src/xai_auth.py login`"
AUTHS = {"auto": ("subscription", "api-key"), "subscription": ("subscription",), "api-key": ("api-key",)}
NAMES = {"subscription": "the subscription", "api-key": "the API key"}
ROOT = pathlib.Path(__file__).resolve().parent.parent


class XaiError(Exception):
    """xAI gave no client secret, or no sign-in. `reason`: no-credentials, limit, refused or unreachable."""

    def __init__(self, reason, words, status=None):
        super().__init__(words)
        self.reason = reason
        self.status = status


def env(name, default=""):
    """A setting from the environment, else from .env in the project root."""
    if name in os.environ:
        return os.environ[name]
    try:
        for line in (ROOT / ".env").read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                return value.strip().strip("'\"")
    except OSError:
        pass
    return default


def clip(text, limit=200):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " …"


def clock(when):
    return time.strftime("%Y-%m-%d %H:%M" if abs(when - time.time()) > 43200 else "%H:%M", time.localtime(when))


def client_id():
    """The OAuth client the speaker signs in as (RASPIDR_XAI_CLIENT_ID)."""
    value = env("RASPIDR_XAI_CLIENT_ID").strip()
    if not value:
        raise XaiError("no-credentials", "RASPIDR_XAI_CLIENT_ID isn't set (.env): no sign-in to the subscription")
    return value


def same_origin(url, other):
    try:
        one, two = urllib.parse.urlsplit(url), urllib.parse.urlsplit(other)
        return (one.scheme, one.hostname, one.port) == (two.scheme, two.hostname, two.port) and "@" not in one.netloc
    except (ValueError, AttributeError, TypeError):
        return False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # a token goes to the address it was meant for or nowhere
        return None


OPENER = urllib.request.build_opener(_NoRedirect)


def ask(method, url, form=None, body=None, bearer=None):
    """(status, the answer as JSON or None, the answer as text) of one request to xAI."""
    headers = {"Accept": "application/json", "User-Agent": "raspidr"}
    data = None
    if form is not None:
        data = urllib.parse.urlencode(form).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with OPENER.open(req, timeout=TIMEOUT) as resp:
            code, text = resp.status, resp.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        code, text = e.code, e.read().decode(errors="replace")
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        host = urllib.parse.urlsplit(url).hostname
        raise XaiError("unreachable", f"no answer from {host} ({clip(e) or type(e).__name__})") from e
    try:
        return code, json.loads(text), text
    except ValueError:
        return code, None, text


def said(code, answer, text):
    """xAI's own words in an answer that is an error, behind the status."""
    parts = []
    for key in ("error", "error_description", "detail", "message"):
        part = answer.get(key) if isinstance(answer, dict) else None
        part = part.get("message") if isinstance(part, dict) else part
        if isinstance(part, str) and part.strip() and part.strip() not in parts:
            parts.append(part.strip())
    words = clip(": ".join(parts[:2]) or text)
    return f"HTTP {code}" + (f": {words}" if words else "")


def away(code):
    """Whether an HTTP status is xAI's own trouble and not its answer to what was asked."""
    return code >= 500 or code == 408


# --- the store ---

def store_file():
    base = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return pathlib.Path(base) / "raspidr" / "xai.json"


def load():
    try:
        store = json.loads(store_file().read_text())
    except (OSError, ValueError):
        return {}
    return store if isinstance(store, dict) else {}


@contextlib.contextmanager
def locked():
    """One process at a time over the store, so that what is read and what is then written belong together: the
    assistant, live.py on its own and this command may all renew the sign-in."""
    path = store_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.with_name(path.name + ".lock"), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # which lets the lock go


def save(store):
    """Whole or not at all, for the owner only: a half-written file would lose a refresh token xAI gives once."""
    path = store_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
            os.fchmod(file.fileno(), 0o600)
            json.dump(store, file, indent=1)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def forget():
    try:
        store_file().unlink()
    except FileNotFoundError:
        return False
    return True


def expiry(answer):
    """When the access token runs out, wall clock: by `expires_in`, else by the token itself when it is a JWT."""
    lasts = answer.get("expires_in")
    if isinstance(lasts, (int, float)) and lasts > 0:
        return time.time() + lasts
    try:
        claims = answer["access_token"].split(".")[1]
        expires = json.loads(base64.urlsafe_b64decode(claims + "=" * (-len(claims) % 4))).get("exp")
    except (IndexError, ValueError, AttributeError):
        return None
    return float(expires) if isinstance(expires, (int, float)) else None


def signed_in(answer, endpoint, before):
    now = time.time()
    return {"access_token": answer["access_token"].strip(),
            "refresh_token": str(answer.get("refresh_token") or before.get("refresh_token") or "").strip(),
            "expires_at": expiry(answer), "token_endpoint": endpoint, "issuer": ISSUER,
            "signed_in_at": before.get("signed_in_at") or now, "renewed_at": now}


def has_tokens(answer):
    return isinstance(answer, dict) and isinstance(answer.get("access_token"), str) and answer["access_token"].strip()


# --- the sign-in ---

def discover():
    """The issuer's device and token endpoints, from its OpenID configuration. They must be the issuer's own."""
    code, answer, text = ask("GET", f"{ISSUER}/.well-known/openid-configuration")
    if code != 200 or not isinstance(answer, dict):
        raise XaiError("unreachable" if away(code) or code == 200 else "refused",
                       f"{ISSUER} did not say where to sign in ({said(code, None, text)})", status=code)
    found = {key: answer.get(key) for key in ("device_authorization_endpoint", "token_endpoint")}
    for key, url in found.items():
        if not isinstance(url, str) or not same_origin(url, ISSUER):
            raise XaiError("refused", f"{ISSUER} names a {key} that is not its own: it is not used")
    return found


def renew(store):
    """Trades the refresh token for new tokens and stores them; the new store."""
    endpoint = store.get("token_endpoint")
    if not isinstance(endpoint, str) or not same_origin(endpoint, ISSUER):  # the file can be edited by hand
        endpoint = discover()["token_endpoint"]
    sent = store.get("refresh_token")
    if not sent:
        raise XaiError("refused", f"the sign-in has no refresh token: {LOGIN} again")
    code, answer, text = ask("POST", endpoint, form={
        "grant_type": "refresh_token", "client_id": client_id(), "refresh_token": sent})
    if code == 200 and has_tokens(answer):
        store = signed_in(answer, endpoint, store)
        with locked():
            save(store)
        return store
    why = said(code, answer, text)
    unreachable = away(code) or code == 429
    ended = not unreachable and isinstance(answer, dict) and answer.get("error") == "invalid_grant"
    with locked():  # the look at the store and the word that the sign-in has ended are one step
        now = load()
        if now.get("access_token") and now.get("refresh_token") not in (None, sent):
            return now  # another process renewed it meanwhile, and spent the refresh token we sent
        if ended:  # the store still holds the token xAI refused: nobody's newer tokens are written over
            save({"ended": why, "ended_at": time.time(), "signed_in_at": store.get("signed_in_at")})
    if unreachable:
        raise XaiError("unreachable", f"xAI did not renew the sign-in ({why})", status=code)
    if ended:
        raise XaiError("refused", f"xAI has ended the sign-in ({why}): {LOGIN} again", status=code)
    raise XaiError("refused", f"xAI did not renew the sign-in ({why})", status=code)


def gone(store):
    if ended := store.get("ended"):
        return f"the sign-in ended at {clock(store.get('ended_at') or 0)} ({ended}): {LOGIN} again"
    return f"not signed in: {LOGIN}"


def access_token(rejected=None):
    """The sign-in's access token: renewed first when it is about to run out, or is the one xAI just rejected."""
    store = load()
    if not store.get("access_token"):
        raise XaiError("no-credentials", gone(store))
    expires = store.get("expires_at")
    if store["access_token"] == rejected or isinstance(expires, (int, float)) and expires - time.time() < SKEW:
        store = renew(store)
    return store["access_token"]


def login(show=print):
    """Signs in by the device-code flow: shows the address and the code, asks the token endpoint until the owner
    has approved, stores the tokens; the new store."""
    found = discover()
    code, answer, text = ask("POST", found["device_authorization_endpoint"],
                             form={"client_id": client_id(), "scope": SCOPE})
    if code != 200 or not isinstance(answer, dict) or not all(
            isinstance(answer.get(key), str) for key in ("device_code", "user_code", "verification_uri")):
        raise XaiError("unreachable" if away(code) else "refused",
                       f"xAI gave no code to sign in with ({said(code, answer, text)})", status=code)
    lasts, wait = (value if isinstance(value, (int, float)) and value > 0 else default
                   for value, default in ((answer.get("expires_in"), CODE_LASTS), (answer.get("interval"), POLL)))
    show("To sign this speaker in to your xAI subscription, open this address in a browser, on any device:\n\n"
         f"  {answer.get('verification_uri_complete') or answer['verification_uri']}\n\n"
         f"and approve the code {answer['user_code']}. Waiting for that, for up to {lasts / 60:.0f} min…")
    deadline = time.monotonic() + lasts
    while True:
        time.sleep(wait)  # before the first question too: nobody has approved yet
        if time.monotonic() > deadline:
            raise XaiError("refused", f"the code ran out before it was approved: {LOGIN} again")
        try:
            code, tokens, text = ask("POST", found["token_endpoint"], form={
                "grant_type": DEVICE_GRANT, "client_id": client_id(), "device_code": answer["device_code"]})
        except XaiError:
            continue  # a lost answer does not end a sign-in the owner may be approving right now
        error = tokens.get("error") if isinstance(tokens, dict) else None
        if code == 200:
            if not has_tokens(tokens) or not tokens.get("refresh_token"):
                raise XaiError("refused", "xAI signed in without a refresh token: the sign-in would not last, so it "
                               "is not kept", status=code)
            store = signed_in(tokens, found["token_endpoint"], {})
            with locked():
                save(store)
            return store
        if error == "slow_down":
            wait += POLL
        elif error == "access_denied":
            raise XaiError("refused", "the sign-in was declined in the browser", status=code)
        elif error == "expired_token":
            raise XaiError("refused", f"the code ran out before it was approved: {LOGIN} again", status=code)
        elif error != "authorization_pending" and not away(code) and code != 429:
            raise XaiError("refused", f"xAI did not sign in ({said(code, tokens, text)})", status=code)


# --- the client secret ---

def mint(bearer):
    """(client secret, when it runs out) for a credential, from the realtime API."""
    code, answer, text = ask("POST", f"{API}/realtime/client_secrets", bearer=bearer,
                             body={"expires_after": {"seconds": SECRET_SECONDS}})
    if code == 200 and isinstance(answer, dict):
        inner = answer.get("client_secret") if isinstance(answer.get("client_secret"), dict) else {}
        token = answer.get("value") or inner.get("value")
        if isinstance(token, str) and token.strip():
            return token.strip(), answer.get("expires_at") or inner.get("expires_at")
    if code == 200:
        raise XaiError("refused", "xAI answered without a client secret", status=code)
    why = said(code, answer, text)
    if code == 429:  # how a plan answers a spent voice allowance
        raise XaiError("limit", f"the limit is reached ({why})", status=code)
    if away(code):
        raise XaiError("unreachable", f"xAI failed ({why})", status=code)
    raise XaiError("refused", f"xAI refused it ({why})", status=code)


def by_subscription():
    token = access_token()
    try:
        return mint(token)
    except XaiError as e:
        if e.status not in STALE:
            raise
    # a token xAI revoked before its time looks good here: only a renewal replaces it, and that is tried once
    return mint(access_token(rejected=token))


def by_api_key():
    key = env("XAI_API_KEY").strip()
    if not key:
        raise XaiError("no-credentials", "XAI_API_KEY is not set")
    return mint(key)


MINTS = {"subscription": by_subscription, "api-key": by_api_key}


def auth_order(auth=None):
    return AUTHS.get(str(auth or env("RASPIDR_XAI_AUTH", "auto")).strip().lower().replace("_", "-"), AUTHS["auto"])


def client_secret(auth=None):
    """A client secret for one realtime session: {"token", "url" (the WebSocket to open with the subprotocol
    `xai-client-secret.<token>`), "by", "model", "how" (words for the log)}. Raises XaiError when no credential
    gives one."""
    tried = []
    for by in auth_order(auth):
        try:
            token, expires_at = MINTS[by]()
        except XaiError as e:
            tried.append((by, e.reason, str(e)))
            continue
        model = env("RASPIDR_LIVE_MODEL", MODEL).strip()
        url = f"wss://{API.partition('://')[2]}/realtime?model={urllib.parse.quote(model, safe='')}"
        return {"token": token, "url": url, "by": by, "model": model, "expires_at": expires_at,
                "how": NAMES[by] + "".join(f", since {NAMES[b]}: {words}" for b, _, words in tried)}
    asked = [reason for _, reason, _ in tried if reason != "no-credentials"]
    raise XaiError(asked[-1] if asked else "no-credentials",
                   "; ".join(f"{NAMES[by]}: {words}" for by, _, words in tried))


# --- the command ---

def say_status():
    store = load()
    if store.get("access_token") and store.get("refresh_token"):
        expires = store.get("expires_at")
        lasts = "has no known end" if not expires else \
            f"{'ran out at' if expires < time.time() else 'lasts until'} {clock(expires)}"
        print(f"Subscription: signed in since {clock(store.get('signed_in_at') or 0)}; the access token {lasts} and "
              "is renewed when a conversation needs it.")
        ok = True
    else:
        print(f"Subscription: {gone(store)}.")
        ok = False
    key = bool(env("XAI_API_KEY").strip())
    print(f"API key: XAI_API_KEY is {'set' if key else 'not set'}.")
    print(f"Order (RASPIDR_XAI_AUTH): {', then '.join(NAMES[by] for by in auth_order())}.")
    print(f"Model: {env('RASPIDR_LIVE_MODEL', MODEL)}. Store: {store_file()}.")
    return ok or key


def main(argv=None):
    """The exit code. No token is ever printed."""
    parser = argparse.ArgumentParser(description="The speaker's sign-in to xAI for the live voice session.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="login|status|logout|secret")
    commands.add_parser("login", help="sign in to the xAI subscription: prints an address and a code, then waits")
    commands.add_parser("status", help="whether signed in, until when the access token lasts, whether a key is set")
    commands.add_parser("logout", help="forget the sign-in")
    secret = commands.add_parser("secret", help="mint a client secret: says by which credential and how fast")
    secret.add_argument("--auth", choices=list(AUTHS), help="in place of RASPIDR_XAI_AUTH")
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            return 0 if say_status() else 1
        if args.command == "logout":
            print(f"Signed out: {store_file()} is removed." if forget() else "There was no sign-in to forget.")
            return 0
        if args.command == "login":
            store = login(lambda text: print(text, flush=True))
            print(f"Signed in: the tokens are in {store_file()}"
                  + (f", the access token lasts until {clock(store['expires_at'])}" if store["expires_at"] else "")
                  + " and is renewed by the speaker itself.")
            return 0
        started = time.monotonic()
        secret = client_secret(args.auth)
        print(f"A client secret by {secret['how']}, in {(time.monotonic() - started) * 1000:.0f} ms, for "
              f"{secret['model']}.")
        return 0
    except XaiError as e:
        print(f"xAI ({e.reason}): {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("given up", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
