"""루트 pytest 설정 (모든 테스트에 적용).

Windows 로컬 환경 한정 우회: 이 개발 PC에서 루프백 소켓의 bind/listen이 간헐적으로
WinError 10014(WSAEFAULT)로 실패한다 (socket.socketpair 단독 실행 시 약 40% 실패, 재시도하면 성공).
asyncio 이벤트 루프는 생성 시 socket.socketpair()를 쓰므로 TestClient 테스트가 무작위로 깨진다.
코드 결함이 아니라 OS/네트워크 스택 문제이므로 테스트 실행 시에만 socketpair를 재시도로 감싼다.
"""

import socket
import sys

if sys.platform == "win32":
    _WSAEFAULT = 10014
    _MAX_ATTEMPTS = 50
    _original_socketpair = socket.socketpair

    def _socketpair_with_retry(*args, **kwargs):
        for attempt in range(_MAX_ATTEMPTS):
            try:
                return _original_socketpair(*args, **kwargs)
            except OSError as e:
                if e.winerror != _WSAEFAULT or attempt == _MAX_ATTEMPTS - 1:
                    raise
        raise AssertionError("unreachable")

    socket.socketpair = _socketpair_with_retry
