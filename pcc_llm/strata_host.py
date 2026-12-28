"""CPython standard-library transport for a local Strata process."""

import http.client

from pcc_llm.strata import StrataError, _check_cancel


class HostResponse:
    def __init__(self, connection, response, cancelled):
        self.connection = connection
        self.response = response
        self.status = response.status
        self.cancelled = cancelled

    def read(self):
        _check_cancel(self.cancelled)
        try:
            return self.response.read1(65536)
        except (OSError, http.client.HTTPException) as error:
            raise StrataError("model_unavailable", str(error)) from error

    def read_all(self):
        data = bytearray()
        while True:
            chunk = self.read()
            if not chunk:
                if self.response.length:
                    raise StrataError("invalid_response", "incomplete Strata HTTP body")
                return bytes(data)
            data.extend(chunk)
            if len(data) > 16 * 1024 * 1024:
                raise StrataError("invalid_response", "oversize Strata response")

    def close(self):
        try:
            self.response.close()
        finally:
            self.connection.close()


class HostClient:
    def __init__(self, port):
        self.address = "127.0.0.1"
        self.port = port

    def request(self, method, target, headers=None, body=b"", cancelled=None):
        _check_cancel(cancelled)
        connection = http.client.HTTPConnection(self.address, self.port, timeout=120)
        try:
            connection.request(method, target, body or None, dict(headers or []))
            return HostResponse(connection, connection.getresponse(), cancelled)
        except (OSError, http.client.HTTPException) as error:
            connection.close()
            raise StrataError("model_unavailable", str(error)) from error
