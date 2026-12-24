#!/usr/bin/env python3
"""
Exoplanet dashboard: local server.

    python prototype/server.py          (or double-click start_dashboard.cmd)
    Then open: http://localhost:8000/exoplanet_prototype.html      (--open does this for you)

It answers your own computer only and does three things besides serving the page:
  /stars                  the example stars in results/stars/
  /analyze?koi=K00069.01  downloads a Kepler star and scores it with the thesis models
  /nasa-proxy?url=...     forwards a lookup to the NASA Exoplanet Archive
"""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import functools, glob, json, os, re, socket, sys, traceback, urllib.parse, urllib.request, webbrowser

PORT = 8000
PAGE = "exoplanet_prototype.html"
ALLOWED_HOST = "exoplanetarchive.ipac.caltech.edu"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOCAL = {"localhost", "127.0.0.1"}
sys.path.insert(0, os.path.join(ROOT, "src"))


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        # A website that points its own name at this computer must not get answers.
        if urllib.parse.urlsplit("//" + self.headers.get("Host", "")).hostname not in LOCAL:
            return self.send_error(403, "Only localhost is served")
        url = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(url.query)
        if url.path == "/stars":
            self._stars()
        elif url.path == "/analyze":
            self._analyze(params.get("koi", [""])[0].strip().upper())
        elif url.path == "/progress":
            self._progress(params.get("koi", [""])[0].strip().upper())
        elif url.path == "/nasa-proxy":
            self._proxy(params.get("url", [""])[0])
        else:
            super().do_GET()

    def _json(self, code, data):
        body = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stars(self):
        stars = []
        for path in sorted(glob.glob(os.path.join(ROOT, "results", "stars", "*.json"))):
            with open(path, encoding="utf8") as f:
                stars.append(json.load(f))
        self._json(200, stars)

    def _analyze(self, koi):
        # Another website may not start downloads here through the visitor's browser.
        if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            return self._json(403, {"error": "Only the dashboard itself may ask for an analysis."})
        if not re.fullmatch(r"K\d{5}\.\d{2}", koi):
            return self._json(400, {"error": "Use a KOI number such as K00069.01."})
        try:
            import dashboard                            # loads the models, so only when needed
        except ImportError as e:
            return self._json(500, {"error": f"A Python package is missing ({e.name}). Start the dashboard with start_dashboard.cmd, or run: pip install -r requirements-dashboard.txt"})
        try:
            self._json(200, dashboard.analyse(koi))
        except dashboard.NotFound as e:
            self._json(404, {"error": str(e)})
        except Exception as e:
            say(traceback.format_exc())
            self._json(502, {"error": f"The analysis of {koi} failed ({type(e).__name__}). Check the internet connection; details are in the server window."})

    def _progress(self, koi):
        """What the running analysis of this star is doing. Must answer at once, so it never waits for an import."""
        steps = getattr(sys.modules.get("dashboard"), "steps", None)
        if steps is None:
            return self._json(200, {"text": "Loading the programs (only the first time)", "share": 0})
        self._json(200, steps.get(koi) or {})

    def _proxy(self, target):
        goal = urllib.parse.urlparse(target)
        if goal.scheme != "https" or goal.hostname != ALLOWED_HOST:      # exact host, not a substring
            return self.send_error(403, f"Only {ALLOWED_HOST} is proxied")
        try:
            req = urllib.request.Request(target, headers={"User-Agent": "ExoplanetPrototype/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                self._json(200, resp.read())
        except Exception as e:
            self.send_error(502, f"Upstream error: {type(e).__name__}")

    def log_message(self, fmt, *args):
        first = str(args[0]) if args else ""      # an error passes its number here
        if "/nasa-proxy" in first or "/analyze" in first:
            say(f"  {first[:80]}")


def say(text):
    """Write to the server window. A window that is gone must not cost the visitor the answer."""
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        pass


def make_server(port=PORT):
    return ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=HERE))


def running(port=PORT):
    """None if the port is free, True if this dashboard answers there, False if another program does."""
    with socket.socket() as s:
        s.settimeout(2)
        if s.connect_ex(("127.0.0.1", port)):
            return None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/{PAGE}", timeout=5) as r:
            return b"Exoplanet Transit Detection" in r.read(5000)
    except OSError:
        return False


if __name__ == "__main__":
    address, show = f"http://localhost:{PORT}/{PAGE}", "--open" in sys.argv
    state = running()                          # Windows would let two servers share the port
    if state is False:
        sys.exit(f"Port {PORT} is used by another program. Close it, or change PORT in prototype/server.py.")
    if state:
        print(f"The dashboard is already running: {address}")
        if show:
            webbrowser.open(address)
        sys.exit()
    sys.stdout.reconfigure(errors="replace")   # the banner emoji must not crash a plain console
    print("\n  🔭  Exoplanet dashboard")
    print(f"  Open → {address}")
    print("  Stop → Ctrl+C, or close this window\n", flush=True)
    try:
        server = make_server()                 # it accepts visitors from here on
        if show:
            webbrowser.open(address)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server stopped.")
