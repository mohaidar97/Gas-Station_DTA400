import os, simpy, random, numpy as np, matplotlib, matplotlib.pyplot as plt

matplotlib.use("Agg")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
SIM_HOURS = 10              # total simulated time
N_PUMPS = 3                 # 3 pumps
ARRIVAL_RATE = 20           # cars per hour (Poisson/exponential interarrival)
MEAN_SERVICE_TIME = 5.0     # minutes per fueling (exponential)
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class Stats:
    def __init__(self):
        self.arrival_times = []
        self.service_start_times = []
        self.departure_times = []
        self.queue_samples = []

    def sample_queue(self, env, resource):
        self.queue_samples.append((env.now, len(resource.queue), resource.count))


def car(env, name, pumps, stats):
    arrive = env.now
    stats.arrival_times.append(arrive)

    with pumps.request() as req:
        yield req
        start = env.now
        stats.service_start_times.append(start)
        service_time = np.random.exponential(MEAN_SERVICE_TIME)
        yield env.timeout(service_time)
        depart = env.now
        stats.departure_times.append(depart)


def arrival_generator(env, pumps, stats):
    while True:
        interarrival = np.random.exponential(60.0 / ARRIVAL_RATE)
        yield env.timeout(interarrival)
        env.process(car(env, f"Car_{len(stats.arrival_times) + 1}", pumps, stats))


def monitor(env, pumps, stats, interval=1.0):
    while True:
        stats.sample_queue(env, pumps)
        yield env.timeout(interval)


def run_sim():
    env = simpy.Environment()
    pumps = simpy.Resource(env, capacity=N_PUMPS)
    stats = Stats()

    env.process(arrival_generator(env, pumps, stats))
    env.process(monitor(env, pumps, stats, interval=1.0))

    env.run(until=SIM_HOURS * 60.0)
    return stats


def plot_and_report(stats):
    font_name = "Times New Roman"
    font_size = 16

    
    t = [x[0] for x in stats.queue_samples]
    q = [x[1] for x in stats.queue_samples]
    b = [x[2] for x in stats.queue_samples]
    plt.figure(figsize=(10, 5))
    plt.plot(t, q, label="Queue length")
    plt.xlabel("Time (minutes)", fontsize=font_size, fontname=font_name)
    plt.ylabel("Queue length (cars)", fontsize=font_size, fontname=font_name)
    plt.title(f"Queue length over time ({N_PUMPS} pumps)", fontsize=font_size, fontname=font_name)
    plt.legend()
    plt.tight_layout()
    qlen_path = os.path.join(OUTPUT_DIR, f"queue_length_{N_PUMPS}pumps.png")
    plt.savefig(qlen_path)
    plt.close()

    
    waits = [s - a for a, s in zip(stats.arrival_times, stats.service_start_times)]
    plt.figure(figsize=(6, 4))
    plt.hist(waits, bins=30)
    plt.xlabel("Queue time (minutes)", fontsize=font_size, fontname=font_name)
    plt.ylabel("Count", fontsize=font_size, fontname=font_name)
    plt.title("Distribution of Queue Times", fontsize=font_size, fontname=font_name)
    plt.tight_layout()
    qhist_path = os.path.join(OUTPUT_DIR, "queue_time_hist.png")
    plt.savefig(qhist_path)
    plt.close()

    waits_np = np.array(waits) if waits else np.array([0.0])
    mean_w = float(np.mean(waits_np))
    p90_w = float(np.percentile(waits_np, 90))
    p95_w = float(np.percentile(waits_np, 95))
    max_q = int(max(q)) if q else 0
    util = (np.mean(b) / N_PUMPS) if b else 0.0
    served = len(stats.departure_times)

    print("=== Gas Station Queue-Only Simulation ===")
    print(f"Time: {SIM_HOURS} h | Pumps: {N_PUMPS} | λ={ARRIVAL_RATE}/h | mean service={MEAN_SERVICE_TIME} min")
    print(f"Served cars: {served}")
    print(f"Queue time (min): mean={mean_w:.2f}, p90={p90_w:.2f}, p95={p95_w:.2f}")
    print(f"Max queue length: {max_q} cars")
    print(f"Empirical utilization: {util*100:.1f}%")
    print(f"Saved: {qlen_path} and {qhist_path}")


if __name__ == "__main__":
    stats = run_sim()
    plot_and_report(stats)
