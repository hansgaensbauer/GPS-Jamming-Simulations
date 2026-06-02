import numpy as np
from scipy.signal import correlate
from numpy.linalg import lstsq
import matplotlib.pyplot as plt

C = 300_000.0  # km/s
CHIP_RATE = 1.023e6  # chips per second
SAMPLE_RATE = CHIP_RATE  # 1 sample per chip
CODE_LENGTH = 1023  # chips per C/A code period

def generate_gold_code(prn_id):
    G1 = np.ones(10, dtype=int)
    G2 = np.ones(10, dtype=int)
    code = []

    # G2 tap selection for PRNs 1–32 (from IS-GPS-200)
    tap_pairs = [
        (2, 6), (3, 7), (4, 8), (5, 9), (1, 9), (2, 10), (1, 8), (2, 9),
        (3, 10), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10),
        (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (1, 3), (4, 6),
        (5, 7), (6, 8), (7, 9), (8, 10), (1, 6), (2, 7), (3, 8), (4, 9)
    ]
    tap1, tap2 = tap_pairs[prn_id - 1]

    for _ in range(1023):
        g1_out = G1[-1]
        g2_out = (G2[-tap1] ^ G2[-tap2]) & 1
        code_bit = g1_out ^ g2_out
        code.append(1 if code_bit == 1 else -1)

        # Shift G1
        new_g1 = G1[2] ^ G1[9]
        G1[1:] = G1[:-1]
        G1[0] = new_g1

        # Shift G2
        new_g2 = G2[1] ^ G2[2] ^ G2[5] ^ G2[7] ^ G2[8] ^ G2[9]
        G2[1:] = G2[:-1]
        G2[0] = new_g2

    return np.array(code)

def elevation_angle(receiver_pos, satellite_pos):
    vec = satellite_pos - receiver_pos
    horizontal_dist = np.linalg.norm(vec[:2])
    return np.degrees(np.arctan2(vec[2], horizontal_dist))

def azimuth_angle(receiver_pos, satellite_pos):
    vec = satellite_pos - receiver_pos
    return (np.degrees(np.arctan2(vec[1], vec[0])) + 360) % 360

class GPSSatellite:
    def __init__(self, prn_id, position, tx_power_dbw=20, healthy=True):
        self.prn_id = prn_id
        self.position = np.array(position)
        self.tx_power_dbw = tx_power_dbw
        self.code = generate_gold_code(prn_id)
        self.lnav_bits = np.random.choice([-1, 1], size=10)
        self.healthy = healthy

    def transmit(self, t):
        code_idx = (t % CODE_LENGTH).astype(int)
        bit_idx = (t // CODE_LENGTH) % len(self.lnav_bits)
        symbol = self.code[code_idx] * self.lnav_bits[bit_idx]
        return symbol.astype(np.complex64)
    
class GPSJammer:
    def __init__(self, position, tx_power_dbw, jammer_type="CW", freq_offset=0):
        self.position = np.array(position)
        self.tx_power_dbw = tx_power_dbw
        self.jammer_type = jammer_type
        self.freq_offset = freq_offset

class GPSMedium:
    def __init__(self, satellites, jammers=None, snr_db=30):
        self.satellites = satellites
        self.jammers = jammers if jammers else []
        self.snr_db = snr_db

    def propagate(self, receiver_pos, t):
        signal = np.zeros_like(t, dtype=np.complex64)
        max_signal_power = 0

        # Satellite signals
        for sat in self.satellites:
            distance = np.linalg.norm(sat.position - receiver_pos)
            delay = int((distance / C) * SAMPLE_RATE)
            phase_shift = np.exp(-1j * 2 * np.pi * delay / CODE_LENGTH)

            tx_power_linear = 10 ** (sat.tx_power_dbw / 10)
            path_gain = tx_power_linear / (distance**2 + 1e-6)

            shifted_t = (t - delay) % CODE_LENGTH
            sat_signal = sat.transmit(shifted_t) * phase_shift * np.sqrt(path_gain)
            signal += sat_signal
            max_signal_power = max(max_signal_power, np.mean(np.abs(sat_signal)**2))

        # Jammers
        for jammer in self.jammers:
            distance = np.linalg.norm(jammer.position - receiver_pos)
            tx_power_linear = 10 ** (jammer.tx_power_dbw / 10)
            path_gain = tx_power_linear / (distance**2 + 1e-6)

            if jammer.jammer_type == "CW":
                jammer_signal = np.sqrt(path_gain) * np.exp(1j * 2 * np.pi * jammer.freq_offset * t / SAMPLE_RATE)
            elif jammer.jammer_type == "NOISE":
                noise = (np.random.normal(0, 1, len(t)) + 1j*np.random.normal(0, 1, len(t)))
                jammer_signal = np.sqrt(path_gain/2) * noise
            else:
                raise ValueError("Unsupported jammer type")
            signal += jammer_signal

        # Receiver noise
        snr_linear = 10 ** (self.snr_db / 10)
        noise_power = max_signal_power / snr_linear
        noise = (np.random.normal(0, np.sqrt(noise_power/2), len(t)) +
                 1j * np.random.normal(0, np.sqrt(noise_power/2), len(t)))
        return signal + noise


class GPSReceiver:
    def __init__(self, satellites, snr_threshold_db=20, elev_min_deg=10, bits=10):
        self.satellites = satellites
        self.snr_threshold_db = snr_threshold_db
        self.elev_min_deg = elev_min_deg
        self.bits = bits
    
    def quantize(self, signal):
        max_val = np.max(np.abs(signal))
        step = 2 * max_val / (2**self.bits)
        return np.clip(np.round(signal.real / step), -(2**(self.bits-1)), 2**(self.bits-1)-1) + \
            1j * np.clip(np.round(signal.imag / step), -(2**(self.bits-1)), 2**(self.bits-1)-1)

    def _circular_correlation(self, signal, code):
        N = len(code)
        sig_fft = np.fft.fft(self.quantize(signal), n=N)
        code_fft = np.fft.fft(code, n=N)
        return np.fft.ifft(sig_fft * np.conj(code_fft))

    def acquire_visible_satellites(self, received_signal, receiver_pos):
        visible = {}
        rejected = {}
        for sat in self.satellites:
            if not sat.healthy:
                rejected[sat.prn_id] = sat
                continue

            elev = elevation_angle(receiver_pos, sat.position)
            # if elev < self.elev_min_deg:
            #     rejected[sat.prn_id] = sat
            #     continue

            # Get correlation
            corr = self._circular_correlation(self.quantize(received_signal), sat.code)
            corr_abs = np.abs(corr)

            peak = np.max(corr_abs)
            noise_floor = np.median(corr_abs)  # or mean outside ±10 chips around the peak
            snr_est_db = 20 * np.log10(peak / noise_floor)

            if snr_est_db >= self.snr_threshold_db:
                visible[sat.prn_id] = sat
            else:
                rejected[sat.prn_id] = sat
        return visible, rejected

    def _estimate_subchip_delay(self, corr):
        peak_idx = np.argmax(np.abs(corr))
        if peak_idx == 0 or peak_idx == len(corr)-1:
            return peak_idx
        y1, y2, y3 = np.abs(corr[peak_idx-1:peak_idx+2])
        delta = 0.5 * (y1 - y3) / (y1 - 2*y2 + y3)  # parabolic interpolation
        return peak_idx + delta

    def correlate_and_estimate(self, received_signal, visible_sats):
        pseudoranges = {}
        for sat in visible_sats.values():
            # True geometric delay in seconds
            distance_true = np.linalg.norm(sat.position - np.array([0, 0, 0]))  # assuming receiver at origin
            delay_seconds = distance_true / C            # in seconds
            delay_samples = delay_seconds * SAMPLE_RATE  # in samples

            # Integer code periods
            integer_periods = int(delay_samples // CODE_LENGTH)

            # Correlation for fractional chip delay            
            corr = self._circular_correlation(received_signal, sat.code)
            delay_chips = self._estimate_subchip_delay(corr) % CODE_LENGTH

            # Combine integer code periods and fractional chips
            total_delay_chips = integer_periods * CODE_LENGTH + delay_chips

            # Convert to distance
            distance = total_delay_chips * (C / CHIP_RATE)
            pseudoranges[sat.prn_id] = (sat.position, distance)
            
        return pseudoranges

    def estimate_position_iterative(self, pseudoranges, max_iter=10, tol=1e-4):
        if len(pseudoranges) < 4:
            print("\tNot enough satellites for 3D fix (need ≥ 4).")
            return [np.nan, np.nan, np.nan]

        pos = np.array([0.0, 0.0, 0.0])
        for _ in range(max_iter):
            A = []
            b = []
            for pos_s, dist in pseudoranges.values():
                diff = pos_s - pos
                r = np.linalg.norm(diff)
                A.append(-(pos_s - pos) / r)
                b.append(dist - r)
            A = np.array(A)
            b = np.array(b)
            delta, *_ = lstsq(A, b, rcond=None)
            pos += delta
            if np.linalg.norm(delta) < tol:
                break
        return pos

def plot_sky(receiver_pos, visible_sats, rejected_sats):
    plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)

    def plot_group(sats, color, label):
        for prn, sat in sats.items():
            az = np.radians(azimuth_angle(receiver_pos, sat.position))
            elev = 90 - elevation_angle(receiver_pos, sat.position)  # 0 at center, 90 at edge
            ax.scatter(az, elev, label=f"PRN {prn}" if label else "", color=color)
        if sats and label:
            ax.scatter([], [], color=color, label=label)  # legend marker

    plot_group(visible_sats, "green", "Visible")
    plot_group(rejected_sats, "red", "Rejected")

    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_rmax(90)
    ax.set_rticks([0, 30, 60, 90])
    ax.set_rlabel_position(135)
    ax.set_title("Satellite Sky Plot", va='bottom')
    plt.legend()
    plt.show()

# Initial simulation with no jamming or land-based backckup
print("Basic GPS:")
satellites = [
    GPSSatellite(1, [21_000, 0, 20_000], tx_power_dbw=25),
    GPSSatellite(2, [-21_000, 5_000, 20_500], tx_power_dbw=20),
    GPSSatellite(3, [10_000, 18_000, 19_800], tx_power_dbw=22),
    GPSSatellite(4, [-12_000, -12_000, 20_200], tx_power_dbw=18),
    GPSSatellite(5, [0, 25_000, 19_900], tx_power_dbw=26)
]

receiver_pos = np.array([0, 0, 0])
medium = GPSMedium(satellites, snr_db=20)
t = np.arange(0, 20000)  # 5 ms at 1.023 MHz
signal = medium.propagate(receiver_pos, t)

receiver = GPSReceiver(satellites)
visible_sats, rejected_sats = receiver.acquire_visible_satellites(signal, receiver_pos)
print("\tVisible satellites:", list(visible_sats.keys()))

pseudoranges = receiver.correlate_and_estimate(signal, visible_sats)
for prn, (pos, dist) in pseudoranges.items():
    print(f"\t\tPRN {prn}: distance={dist:.2f} km, true={np.linalg.norm(pos - receiver_pos):.2f} km")

est_pos = receiver.estimate_position_iterative(pseudoranges)

print("\tEstimated position:", est_pos)
print("\tTrue position:", receiver_pos)

# begin jamming

print("\nWith Jamming:")

jammers = [
    GPSJammer(position=[80, 0, 0], tx_power_dbw=50, jammer_type="NOISE", freq_offset=1000)
]

medium = GPSMedium(satellites,jammers=jammers, snr_db=20)

signal = medium.propagate(receiver_pos, t)

# receiver = GPSReceiver(satellites)
visible_sats, rejected_sats = receiver.acquire_visible_satellites(signal, receiver_pos)
print("\tVisible satellites:", list(visible_sats.keys()))

pseudoranges = receiver.correlate_and_estimate(signal, visible_sats)
for prn, (pos, dist) in pseudoranges.items():
    print(f"\t\tPRN {prn}: distance={dist:.2f} km, true={np.linalg.norm(pos - receiver_pos):.2f} km")

est_pos = receiver.estimate_position_iterative(pseudoranges)

print("\tEstimated position:", est_pos)
print("\tTrue position:", receiver_pos)

# Add land-based backup
print("\nWith Jamming and Land Based Backup")
satellites = [
    GPSSatellite(1, [21_000, 0, 20_000], tx_power_dbw=25),
    GPSSatellite(2, [-21_000, 5_000, 20_500], tx_power_dbw=20),
    GPSSatellite(3, [10_000, 18_000, 19_800], tx_power_dbw=22),
    GPSSatellite(4, [-12_000, -12_000, 20_200], tx_power_dbw=18),
    GPSSatellite(5, [0, 25_000, 19_900], tx_power_dbw=26),
    GPSSatellite(6, [.15, .25, 0.2], tx_power_dbw=5),
    GPSSatellite(7, [0.2, 1, 0.08], tx_power_dbw=22),
    GPSSatellite(8, [-1.2, -0.04, 0], tx_power_dbw=18),
    GPSSatellite(9, [0.5, 0.04, 0.1], tx_power_dbw=26)
]

receiver = GPSReceiver(satellites)

medium = GPSMedium(satellites,jammers=jammers, snr_db=20)

signal = medium.propagate(receiver_pos, t)

visible_sats, rejected_sats = receiver.acquire_visible_satellites(signal, receiver_pos)
print("\tVisible satellites:", list(visible_sats.keys()))

pseudoranges = receiver.correlate_and_estimate(signal, visible_sats)
for prn, (pos, dist) in pseudoranges.items():
    print(f"\t\tPRN {prn}: distance={dist:.2f} km, true={np.linalg.norm(pos - receiver_pos):.2f} km")

est_pos = receiver.estimate_position_iterative(pseudoranges)
print("\tEstimated position:", est_pos)
print("\tTrue position:", receiver_pos)
