"""
URL adapter for downloading files directly from the web.

Supports downloading and loading CSV, Excel, and Parquet files from URLs.
Enforces http/https-only scheme to prevent local file exfiltration (audit F-40).
"""

import http.client
import ipaddress
import logging
import socket
import tempfile
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import pandas as pd

from ...redaction import redact_text, redact_url
from ..base import DataSourceAdapter
from .file_adapter import FileAdapter

logger = logging.getLogger(__name__)

_ALLOWED_SCHEMES = {"http", "https"}

# Defaults for download safety limits
_DEFAULT_TIMEOUT_SECONDS = 60
_DEFAULT_MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
_DEFAULT_MAX_REDIRECTS = 10


def _check_ip_address(ip_obj_or_str: ipaddress.IPv4Address | ipaddress.IPv6Address | str) -> None:
    """Raise ValueError if the IP address is non-global, private, internal, or multicast."""
    ip = ipaddress.ip_address(ip_obj_or_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        not ip.is_global
        or ip.is_private
        or ip.is_reserved
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
    ):
        raise ValueError(
            f"URL resolves to a private/internal address ({ip}). "
            "Requests to internal networks are blocked because "
            "'block_private_ips' is enabled."
        )


def _format_load_error(url: str, exc: Exception) -> str:
    """Build a credential-redacted error message for URL download/load failures."""
    detail = redact_text(str(exc))
    try:
        password = urlparse(url).password
    except ValueError:
        password = None
    if password:
        detail = detail.replace(password, "***")
    return f"Error downloading or loading data from URL {redact_url(url)}: {detail}"


def _create_pinned_connection(
    address: tuple[str, int],
    timeout: Any = socket._GLOBAL_DEFAULT_TIMEOUT,
    source_address: tuple[str, int] | None = None,
) -> socket.socket:
    """Resolve *address*, validate every IP, and connect without re-resolving."""
    host, port = address
    addr_infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    if not addr_infos:
        raise ValueError(
            f"Could not resolve hostname '{host}'; aborting because 'block_private_ips' is enabled."
        )

    for _af, _socktype, _proto, _canon, sa in addr_infos:
        if not sa or not sa[0]:
            raise ValueError(
                f"Resolved address for '{host}' is unavailable; "
                "aborting because 'block_private_ips' is enabled."
            )
        _check_ip_address(sa[0])

    exceptions: list[OSError] = []
    for af, socktype, proto, _canon, sa in addr_infos:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            peername = sock.getpeername()
            if not peername or not peername[0]:
                raise ValueError(
                    "Peer IP address unavailable on socket; "
                    "aborting because 'block_private_ips' is enabled."
                )
            _check_ip_address(peername[0])
            exceptions.clear()
            return sock
        except OSError as exc:
            exceptions.append(exc)
            if sock is not None:
                sock.close()
        except Exception:
            if sock is not None:
                sock.close()
            raise

    try:
        raise exceptions[0]
    finally:
        exceptions.clear()


class _SafeConnectionMixin:
    """Mixin for HTTP(S)Connection that pins and validates peers fail-closed."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _create_pinned_connection

    def connect(self) -> None:
        super().connect()
        if not self.sock:
            raise ValueError(
                "Connection socket unavailable for peer validation; "
                "aborting because 'block_private_ips' is enabled."
            )
        try:
            peername = self.sock.getpeername()
        except OSError as e:
            self.close()
            raise ValueError(
                "Peer IP address unavailable on socket; "
                "aborting because 'block_private_ips' is enabled."
            ) from e
        if not peername or not peername[0]:
            self.close()
            raise ValueError(
                "Peer IP address unavailable on socket; "
                "aborting because 'block_private_ips' is enabled."
            )
        try:
            _check_ip_address(peername[0])
        except ValueError:
            self.close()
            raise


class SafeHTTPConnection(_SafeConnectionMixin, http.client.HTTPConnection):
    """HTTPConnection that validates and pins peer IP upon connection establishment."""


class SafeHTTPSConnection(_SafeConnectionMixin, http.client.HTTPSConnection):
    """HTTPSConnection that validates and pins peer IP upon connection establishment."""


def _validate_transport_peer(transport: Any) -> None:
    """Fail-closed validation of an asyncio transport's connected peer IP."""
    if transport is None:
        raise ValueError(
            "Connection transport unavailable for peer validation; "
            "aborting because 'block_private_ips' is enabled."
        )
    sock = transport.get_extra_info("socket")
    if sock is not None:
        try:
            peername = sock.getpeername()
        except OSError as e:
            raise ValueError(
                "Peer IP address unavailable on connection; "
                "aborting because 'block_private_ips' is enabled."
            ) from e
    else:
        peername = transport.get_extra_info("peername")

    if not peername or not peername[0]:
        raise ValueError(
            "Peer IP address unavailable on connection; "
            "aborting because 'block_private_ips' is enabled."
        )
    _check_ip_address(peername[0])


def _build_safe_aiohttp_connector(aiohttp_module: Any) -> Any:
    """Build an aiohttp TCPConnector that pins and validates IPs before sending requests."""

    class _ValidatingResolver(aiohttp_module.abc.AbstractResolver):
        def __init__(self, wrapped: Any) -> None:
            self._wrapped = wrapped

        async def resolve(
            self,
            host: str,
            port: int = 0,
            family: socket.AddressFamily = socket.AF_INET,
        ) -> list[Any]:
            hosts = await self._wrapped.resolve(host, port, family=family)
            if not hosts:
                raise ValueError(
                    f"Could not resolve hostname '{host}'; "
                    "aborting because 'block_private_ips' is enabled."
                )
            for entry in hosts:
                resolved_ip = entry.get("host") if isinstance(entry, dict) else None
                if not resolved_ip:
                    raise ValueError(
                        f"Resolved address for '{host}' is unavailable; "
                        "aborting because 'block_private_ips' is enabled."
                    )
                _check_ip_address(resolved_ip)
            return hosts

        async def close(self) -> None:
            await self._wrapped.close()

    class _SafeTCPConnector(aiohttp_module.TCPConnector):
        def __init__(self, **kwargs: Any) -> None:
            kwargs.setdefault("use_dns_cache", False)
            kwargs.setdefault("force_close", True)
            if not kwargs.get("resolver"):
                kwargs["resolver"] = _ValidatingResolver(aiohttp_module.DefaultResolver())
            super().__init__(**kwargs)

        async def _resolve_host(self, host: str, port: int, traces: Any = None) -> list[Any]:
            hosts = await super()._resolve_host(host, port, traces=traces)
            if not hosts:
                raise ValueError(
                    f"Could not resolve hostname '{host}'; "
                    "aborting because 'block_private_ips' is enabled."
                )
            for entry in hosts:
                resolved_ip = entry.get("host") if isinstance(entry, dict) else None
                if not resolved_ip:
                    raise ValueError(
                        f"Resolved address for '{host}' is unavailable; "
                        "aborting because 'block_private_ips' is enabled."
                    )
                _check_ip_address(resolved_ip)
            return hosts

        async def _wrap_create_connection(self, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
            transp, proto = await super()._wrap_create_connection(*args, **kwargs)
            try:
                _validate_transport_peer(transp)
            except Exception:
                transp.close()
                raise
            return transp, proto

        async def connect(self, req: Any, traces: Any, timeout: Any) -> Any:
            conn = await super().connect(req, traces, timeout)
            try:
                _validate_transport_peer(conn.transport)
            except Exception:
                conn.close()
                raise
            return conn

    return _SafeTCPConnector()


class SafeHTTPHandler(urllib.request.HTTPHandler):
    """HTTPHandler that uses SafeHTTPConnection to prevent DNS-rebinding SSRF."""

    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(SafeHTTPConnection, req)


class SafeHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPSHandler that uses SafeHTTPSConnection to prevent DNS-rebinding SSRF."""

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(SafeHTTPSConnection, req, context=self._context)


class ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that validates scheme and IP for every redirect hop."""

    def __init__(
        self,
        *,
        block_private_ips: bool = False,
        allow_redirects: bool = True,
        max_redirects: int = _DEFAULT_MAX_REDIRECTS,
    ) -> None:
        super().__init__()
        self.block_private_ips = block_private_ips
        self.allow_redirects = allow_redirects
        self.max_redirects = max_redirects
        self.redirect_count = 0

    def http_error_302(self, req, fp, code, msg, headers):
        if not self.allow_redirects:
            if fp:
                fp.close()
            raise ValueError(f"HTTP redirect ({code}) blocked because redirects are disabled.")

        self.redirect_count += 1
        if self.redirect_count > self.max_redirects:
            if fp:
                fp.close()
            raise ValueError(f"Too many redirects (maximum {self.max_redirects} allowed).")

        if "location" in headers:
            newurl = headers["location"]
        elif "uri" in headers:
            newurl = headers["uri"]
        else:
            return None

        full_url = urljoin(req.full_url, newurl)
        try:
            UrlAdapter._validate_url(full_url, block_private_ips=self.block_private_ips)
        except Exception:
            if fp:
                fp.close()
            raise

        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_302
    http_error_303 = http_error_302
    http_error_307 = http_error_302
    http_error_308 = http_error_302


class UrlAdapter(DataSourceAdapter):
    """
    Adapter for downloading data from Web URLs.

    Config example::

        {
            "type": "url",
            "url": "https://raw.githubusercontent.com/.../data.csv",
            "format": "csv",  # csv, excel, parquet (auto-detected from URL)

            # Column mapping
            "time_column": "date",
            "target_column": "value",
            "exog_columns": ["feature1", "feature2"],

            # Options are passed identically as FileAdapter
            "csv_options": { ... },
            "parse_dates": True,
            "frequency": "D",

            # Security / safety options
            "block_private_ips": False,       # opt-in SSRF protection
            "allow_redirects": True,          # allow HTTP redirects
            "max_redirects": 10,              # maximum redirect hops
            "download_timeout_seconds": 60,   # per-request timeout
            "max_download_bytes": 104857600,  # 100 MB download cap
        }

    Notes
    -----
    * Only ``http`` and ``https`` schemes are allowed. ``file://``, ``ftp://``
      etc. are rejected on initial requests and across all redirect hops to
      prevent local file exfiltration and cross-protocol attacks.
    * The optional ``block_private_ips`` flag validates that hostnames resolve to
      public addresses, rejecting private, reserved, loopback, or link-local
      destinations. This is **opt-in** because self-hosted / LAN data sources
      are legitimate.
    * When ``block_private_ips`` is enabled, the boundary is strictly enforced
      across the full connection lifecycle:

      - Every HTTP redirect hop is validated before following; redirects targeting
        private or internal IP addresses or disallowed schemes are rejected.
      - The resolver, connector, and underlying socket peer IP are validated and
        pinned before any HTTP request is sent, failing closed if peer
        validation is unavailable.

    * HTTP redirects can be controlled via ``allow_redirects`` (default True)
      and ``max_redirects`` (default 10).
    """

    @staticmethod
    def _validate_url(url: str, *, block_private_ips: bool = False) -> None:
        """Validate URL scheme and, optionally, block private/internal IPs.

        Parameters
        ----------
        url : str
            The URL to validate.
        block_private_ips : bool, default False
            If True, resolve the hostname and reject private / reserved /
            loopback / link-local addresses.

        Raises
        ------
        ValueError
            For disallowed schemes, missing hostnames, unresolvable hosts,
            or (when opted-in) private IP addresses.
        """
        parsed = urlparse(url)

        # 1. Scheme check — always enforced
        if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
            raise ValueError(
                f"URL scheme '{parsed.scheme}' is not allowed. "
                f"Only {_ALLOWED_SCHEMES} are permitted."
            )

        # 2. Hostname must be present
        hostname = parsed.hostname
        if not hostname:
            raise ValueError("URL must contain a valid hostname.")

        # 3. (Opt-in) Resolve hostname and block private / reserved IP ranges
        if block_private_ips:
            try:
                addr_infos = socket.getaddrinfo(hostname, None)
            except socket.gaierror as e:
                raise ValueError(f"Could not resolve hostname '{hostname}': {e}") from e

            if not addr_infos:
                raise ValueError(
                    f"Could not resolve hostname '{hostname}'; "
                    "aborting because 'block_private_ips' is enabled."
                )

            for _family, _type, _proto, _canon, sockaddr in addr_infos:
                _check_ip_address(sockaddr[0])

    async def load_async(self, job_id: str | None = None) -> pd.DataFrame:
        """Download and load data asynchronously with progress reporting."""
        url = self.config.get("url")
        if not url:
            raise ValueError("Config must contain 'url' key")

        # Validate URL before making any network request
        block_private = self.config.get("block_private_ips", False)
        allow_redirects = self.config.get("allow_redirects", True)
        max_redirects = self.config.get("max_redirects", _DEFAULT_MAX_REDIRECTS)
        self._validate_url(url, block_private_ips=block_private)

        timeout = self.config.get("download_timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)
        max_bytes = self.config.get("max_download_bytes", _DEFAULT_MAX_DOWNLOAD_BYTES)

        parsed_url = urlparse(url)
        filename = Path(parsed_url.path).name
        if not filename:
            filename = "downloaded_data"

        temp_dir = tempfile.TemporaryDirectory()
        temp_file_path = Path(temp_dir.name) / filename

        try:
            import aiohttp

            from sktime_mcp.runtime.jobs import get_job_manager

            job_manager = get_job_manager()

            client_timeout = aiohttp.ClientTimeout(total=timeout)
            connector = _build_safe_aiohttp_connector(aiohttp) if block_private else None
            current_url = url
            redirect_count = 0

            async with aiohttp.ClientSession(
                connector=connector,
                timeout=client_timeout,
            ) as session:
                while True:
                    self._validate_url(current_url, block_private_ips=block_private)
                    async with session.get(current_url, allow_redirects=False) as response:
                        if response.status in (301, 302, 303, 307, 308):
                            if not allow_redirects:
                                raise ValueError(
                                    f"HTTP redirect ({response.status}) blocked because "
                                    "redirects are disabled."
                                )
                            redirect_count += 1
                            if redirect_count > max_redirects:
                                raise ValueError(
                                    f"Too many redirects (maximum {max_redirects} allowed)."
                                )
                            location = response.headers.get("Location")
                            if not location:
                                raise ValueError(
                                    f"Redirect response {response.status} missing 'Location' header."
                                )
                            current_url = urljoin(current_url, location)
                            continue

                        if response.status != 200:
                            raise ValueError(
                                f"Error downloading from URL {redact_url(current_url)}: "
                                f"HTTP {response.status}"
                            )

                        final_name = Path(urlparse(current_url).path).name
                        if final_name and (
                            not Path(filename).suffix or filename == "downloaded_data"
                        ):
                            filename = final_name
                            temp_file_path = Path(temp_dir.name) / filename

                        total_size = int(response.headers.get("Content-Length", 0))
                        downloaded = 0

                        with temp_file_path.open("wb") as f:
                            async for chunk in response.content.iter_chunked(1024 * 64):
                                downloaded += len(chunk)
                                if downloaded > max_bytes:
                                    raise ValueError(
                                        f"Download exceeded maximum size of "
                                        f"{max_bytes / 1024 / 1024:.0f} MB. "
                                        f"Increase 'max_download_bytes' in config if needed."
                                    )
                                f.write(chunk)

                                if job_id and total_size > 0:
                                    progress = (downloaded / total_size) * 100
                                    job_manager.update_job(
                                        job_id,
                                        current_step=f"Downloading: {progress:.1f}% ({downloaded / 1024 / 1024:.2f}MB)",
                                    )
                        break

            # Use FileAdapter to load the downloaded file
            file_config = dict(self.config)
            file_config["type"] = "file"
            file_config["path"] = str(temp_file_path)

            file_adapter = FileAdapter(file_config)

            if job_id:
                job_manager.update_job(job_id, current_step="Parsing data file...")

            import asyncio

            loop = asyncio.get_running_loop()
            df = await loop.run_in_executor(None, file_adapter.load)

            self._data = df
            self._metadata = file_adapter.get_metadata()
            self._metadata["source"] = "url"
            self._metadata["url"] = redact_url(url)

            if "path" in self._metadata:
                del self._metadata["path"]

            return df

        except Exception as e:
            password = parsed_url.password
            cause = None if (password and password in str(e)) else e
            raise ValueError(_format_load_error(url, e)) from cause

        finally:
            temp_dir.cleanup()

    def load(self) -> pd.DataFrame:
        """Download and load data synchronously."""
        url = self.config.get("url")
        if not url:
            raise ValueError("Config must contain 'url' key")

        # Validate URL before making any network request
        block_private = self.config.get("block_private_ips", False)
        allow_redirects = self.config.get("allow_redirects", True)
        max_redirects = self.config.get("max_redirects", _DEFAULT_MAX_REDIRECTS)
        self._validate_url(url, block_private_ips=block_private)

        timeout = self.config.get("download_timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)
        max_bytes = self.config.get("max_download_bytes", _DEFAULT_MAX_DOWNLOAD_BYTES)

        # Determine a filename / extension from the URL if possible
        parsed_url = urlparse(url)
        path = parsed_url.path
        filename = Path(path).name
        if not filename:
            filename = "downloaded_data"

        # Create a temporary directory to store the downloaded file
        temp_dir = tempfile.TemporaryDirectory()
        temp_file_path = Path(temp_dir.name) / filename

        try:
            handlers: list[Any] = [
                ValidatingRedirectHandler(
                    block_private_ips=block_private,
                    allow_redirects=allow_redirects,
                    max_redirects=max_redirects,
                )
            ]
            if block_private:
                handlers.extend([SafeHTTPHandler(), SafeHTTPSHandler()])

            opener = urllib.request.build_opener(*handlers)
            req = urllib.request.Request(url)
            response = opener.open(req, timeout=timeout)
            try:
                final_name = Path(urlparse(response.geturl()).path).name
                if final_name and (not Path(filename).suffix or filename == "downloaded_data"):
                    filename = final_name
                    temp_file_path = Path(temp_dir.name) / filename

                downloaded = 0
                with temp_file_path.open("wb") as f:
                    while True:
                        chunk = response.read(1024 * 64)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > max_bytes:
                            raise ValueError(
                                f"Download exceeded maximum size of "
                                f"{max_bytes / 1024 / 1024:.0f} MB. "
                                f"Increase 'max_download_bytes' in config if needed."
                            )
                        f.write(chunk)
            finally:
                response.close()

            # Prepare config for FileAdapter
            file_config = dict(self.config)
            file_config["type"] = "file"
            file_config["path"] = str(temp_file_path)

            file_adapter = FileAdapter(file_config)
            df = file_adapter.load()

            # Update metadata to reflect the URL source
            self._data = df
            self._metadata = file_adapter.get_metadata()
            self._metadata["source"] = "url"
            self._metadata["url"] = redact_url(url)

            # Remove the temporary local path set by FileAdapter
            if "path" in self._metadata:
                del self._metadata["path"]

            return df

        except Exception as e:
            password = parsed_url.password
            cause = None if (password and password in str(e)) else e
            raise ValueError(_format_load_error(url, e)) from cause

        finally:
            # Clean up the temporary directory
            temp_dir.cleanup()

    def validate(self, data: pd.DataFrame) -> tuple[bool, dict[str, Any]]:
        """Validate URL data using pandas adapter validation."""
        from .pandas_adapter import PandasAdapter

        # Reuse pandas validation logic
        pandas_adapter = PandasAdapter({"data": data})
        return pandas_adapter.validate(data)
