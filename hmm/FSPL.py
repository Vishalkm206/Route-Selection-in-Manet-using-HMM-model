import math

def get_signal_strength(tx_power_dbm, distance_m, freq_mhz=2400):
    if distance_m == 0:
        return tx_power_dbm
    fspl = 20 * math.log10(distance_m) + 20 * math.log10(freq_mhz) - 147.55
    return tx_power_dbm - fspl