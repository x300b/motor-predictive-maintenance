"""Vibration feature extraction and baseline anomaly scoring."""
import math
import statistics
import random

def features(samples, rate):
    if len(samples)<16 or rate<=0:
        raise ValueError("Insufficient vibration data")
    mean=statistics.mean(samples)
    centered=[s-mean for s in samples]
    rms=math.sqrt(statistics.mean(x*x for x in centered))
    peak=max(map(abs,centered))
    kurtosis=statistics.mean(x**4 for x in centered)/(rms**4 or 1)
    energies=[]
    for k in range(1,len(centered)//2+1):
        real=sum(x*math.cos(2*math.pi*k*i/len(centered)) for i,x in enumerate(centered))
        imag=sum(x*math.sin(2*math.pi*k*i/len(centered)) for i,x in enumerate(centered))
        energies.append(real*real+imag*imag)
    dominant=(1+energies.index(max(energies)))*rate/len(centered)
    return [rms,peak/(rms or 1),kurtosis,dominant]

class Baseline:
    def fit(self, rows):
        if len(rows)<3: raise ValueError("Three baseline windows required")
        columns=list(zip(*rows))
        self.means=[statistics.mean(c) for c in columns]
        self.scales=[max(statistics.stdev(c),0.01) for c in columns]
    def score(self, row):
        return math.sqrt(sum(((x-m)/s)**2 for x,m,s in zip(row,self.means,self.scales))/len(row))

if __name__=="__main__":
    rng=random.Random(5)
    def vibration(amplitude):
        return [amplitude*math.sin(2*math.pi*30*i/256)+rng.gauss(0,.025) for i in range(256)]
    model=Baseline()
    model.fit([features(vibration(1),256) for _ in range(10)])
    healthy=model.score(features(vibration(1),256))
    fault=model.score(features(vibration(2.5),256))
    assert fault>healthy
    print({"healthy":healthy,"fault":fault})

