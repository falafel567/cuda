import csv, os, sys

def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/results.csv"
    cpu_tdp = float(sys.argv[2]) if len(sys.argv) > 2 else 45.0   # Intel Core i5-8300H
    gpu_tdp = float(sys.argv[3]) if len(sys.argv) > 3 else 50.0   # NVIDIA GeForce GTX 1050 Mobile

    if not os.path.exists(csv_path):
        print(f"Brak pliku: {csv_path}")
        return

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print(f"Zaladowano {len(rows)} rekordow z {csv_path}")
    print(f"Moc nominalna: CPU={cpu_tdp} W, GPU={gpu_tdp} W")
    print(f"{'Wariant':<10} {'N':>6} {'R':>4} {'BS':>4} {'Czas [s]':>12} {'GFLOP/s':>10} {'CGMA':>8} {'Energia [J]':>12} {'Weryf.':>6}")
    print("-" * 82)
    for r in rows:
        t = float(r["time_s"])
        power = cpu_tdp if r["variant"].startswith("CPU") else gpu_tdp
        energy = power * t
        print(f"{r['variant']:<10} {int(r['N']):>6} {int(r['R']):>4} {int(r['BS']):>4} {t:>12.6f} {float(r['gflops']):>10.2f} {float(r['cgma']):>8.3f} {energy:>12.4f} {r['verify']:>6}")

if __name__ == "__main__":
    main()
