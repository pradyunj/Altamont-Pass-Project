import math

from altamont import config


class Turbine:
    def __init__(self):
        self.pitch = config.PITCH_OPERATING_DEG
        self.target_pitch = config.PITCH_OPERATING_DEG
        self.rpm = config.NOMINAL_RPM

    def set_feathered(self, feathered: bool):
        if feathered:
            self.target_pitch = config.PITCH_FEATHERED_DEG
        else:
            self.target_pitch = config.PITCH_OPERATING_DEG

    def feather_fraction(self) -> float:
        return (self.pitch - config.PITCH_OPERATING_DEG) / (config.PITCH_FEATHERED_DEG - config.PITCH_OPERATING_DEG)

    def step(self, dt: float):
        rate = (self.target_pitch - self.pitch) / config.PITCH_TIME_CONSTANT_S
        rate = max(-config.PITCH_RATE_MAX_DEG_S, min(config.PITCH_RATE_MAX_DEG_S, rate))
        self.pitch = max(config.PITCH_OPERATING_DEG, min(config.PITCH_FEATHERED_DEG, self.pitch + rate * dt))

        target_rpm = config.NOMINAL_RPM - self.feather_fraction() * (config.NOMINAL_RPM - config.FEATHERED_RPM)
        self.rpm += (target_rpm - self.rpm) * (1 - math.exp(-dt / config.ROTOR_TIME_CONSTANT_S))


class SerialLink:
    def __init__(self, port: str = config.SERIAL_PORT, baudrate: int = config.SERIAL_BAUDRATE):
        import serial
        self.ser = serial.Serial(port, baudrate, timeout=0.1)
        self.last_sent = None

    def send_pitch(self, degrees: float):
        if degrees != self.last_sent:
            self.ser.write(f"PITCH:{degrees:.1f}\n".encode())
            self.last_sent = degrees

    def close(self):
        self.ser.close()
