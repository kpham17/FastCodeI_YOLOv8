"""Collect two-second host CPU utilization and frequency observations."""
import csv, time, pathlib, sys
root=pathlib.Path("/sys/devices/system/cpu")
cpus=sorted(int(p.name[3:]) for p in root.glob("cpu[0-9]*")
            if p.name[3:].isdigit() and (p/"cpufreq/scaling_cur_freq").is_file())
def counters():
    return {int(line.split()[0][3:]):list(map(int,line.split()[1:9]))
            for line in pathlib.Path("/proc/stat").read_text().splitlines()
            if line.startswith("cpu") and line[3:4].isdigit()}
old=counters()
with open(sys.argv[1],"w",buffering=1) as f:
    w=csv.writer(f,lineterminator="\n"); w.writerow(("timestamp","cpu","busy_pct","freq_khz"))
    while True:
        time.sleep(2)
        new=counters()
        now=time.time()
        for c in cpus:
            d=[a-b for a,b in zip(new[c],old[c])]
            freq=(root/f"cpu{c}/cpufreq/scaling_cur_freq").read_text().strip()
            w.writerow((now,c,100*(1-(d[3]+d[4])/max(sum(d),1)),freq))
        old=new
