"""
osc.py — OSC 번들 송신
"""
from pythonosc.udp_client import SimpleUDPClient
from pythonosc.osc_bundle_builder import OscBundleBuilder, IMMEDIATELY
from pythonosc.osc_message_builder import OscMessageBuilder


def create_osc_client(ip: str, port: int) -> SimpleUDPClient:
    """OSC 클라이언트 생성"""
    client = SimpleUDPClient(ip, port)
    print(f"[OSC] 송신 대상: {ip}:{port}")
    return client


def send_osc_bundle(state, track_id: int, joint_data: dict):
    """관절 데이터를 OSC 번들로 송신"""
    bundle = OscBundleBuilder(IMMEDIATELY)
    for name, (x, y, z) in joint_data.items():
        msg = OscMessageBuilder(address=f"/pose/{track_id}/{name}")
        msg.add_arg(float(x))
        msg.add_arg(float(y))
        msg.add_arg(float(z))
        bundle.add_content(msg.build())
    state.osc_client.send(bundle.build())
