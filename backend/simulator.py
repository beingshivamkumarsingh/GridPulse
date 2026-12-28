"""Stateful virtual smart meter. This is a software simulation, not field hardware."""
from __future__ import annotations
import math, random
from datetime import datetime, timezone

VALID_SCENARIOS = {"normal","cloud_cover","load_surge","harmonic_fault"}

class VirtualSmartMeter:
    def __init__(self):
        self.tick = 0
        self.scenario = "normal"
        self.reset()

    def reset(self):
        self.tick = 0
        self.scenario = "normal"
        self.frequency = 50.0
        self.voltage = 230.0
        self.solar = 55.0
        self.load = 48.0
        self.thd = 2.0

    def set_scenario(self, mode):
        if mode not in VALID_SCENARIOS:
            raise ValueError(f"Scenario must be one of {sorted(VALID_SCENARIOS)}")
        self.scenario = mode

    def next_tick(self):
        self.tick += 1
        phase = self.tick
        target_solar = 55 + 4*math.sin(phase/45)
        target_load = 48 + 3*math.sin(phase/31)
        target_thd = 2.0
        voltage_bias = 0.0
        if self.scenario == "cloud_cover":
            target_solar = 12 + 2*math.sin(phase/7)
        elif self.scenario == "load_surge":
            target_load = 83 + 3*math.sin(phase/9)
        elif self.scenario == "harmonic_fault":
            target_thd = 10.0 + random.uniform(-.8,.8)
            voltage_bias = -9.0
        self.solar += .35*(target_solar-self.solar) + random.gauss(0,.35)
        self.load += .35*(target_load-self.load) + random.gauss(0,.4)
        self.thd += .35*(target_thd-self.thd) + random.gauss(0,.12)
        deficit = self.load-self.solar
        target_freq = 50.0 - .0105*deficit
        self.frequency += .32*(target_freq-self.frequency) + random.gauss(0,.012)
        self.voltage += .28*((230.0 - max(deficit-5,0)*.045 + voltage_bias)-self.voltage) + random.gauss(0,.35)
        return {"timestamp":datetime.now(timezone.utc).isoformat(),
                "frequency_hz":round(self.frequency,4),
                "voltage_v":round(self.voltage,3),
                "solar_kw":round(max(0,self.solar),3),
                "load_kw":round(max(0,self.load),3),
                "thd_percent":round(max(.1,self.thd),3)}
