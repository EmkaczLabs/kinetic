from threading import Event

from kinetic.emergency import EmergencyStopServer, request_emergency_stop


def test_per_user_emergency_stop_notifies_active_session():
    stopped = Event()
    server = EmergencyStopServer(stopped.set)
    try:
        assert request_emergency_stop()
        assert stopped.wait(timeout=1)
    finally:
        server.close()
