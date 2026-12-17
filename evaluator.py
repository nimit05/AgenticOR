"""Local proxy evaluator. Candidate files are parsed as data and never imported."""
import math
import random
import re
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from solve import solve


def parameters(source):
    values = []
    for name, low, high in [('POWER', 0, 3), ('BIAS', 0.1, 100)]:
        matches = re.findall(rf'^{name} *= *([0-9]+(?:[.][0-9]+)?) *$', source, re.M)
        if len(matches) != 1 or not low <= float(matches[0]) <= high:
            raise ValueError(name)
        values.append(float(matches[0]))
    return values


def instance(seed):
    rng = random.Random(seed)
    n = 7 + seed % 5
    points = {i: (rng.randrange(100), rng.randrange(100)) for i in range(1, n+1)}
    costs = {str((i,j)).replace(' ', ''): math.ceil(math.dist(points[i], points[j]))
             for i,j in combinations(points, 2)}
    data = dict(n=n, depot=1, prizes={str(i): rng.randint(1, 100) for i in points},
                travel_times=costs, t0=rng.randint(120, 260))
    data['prizes']['1'] = 0
    data['t0'] = max(data['t0'], min(distance(data,1,i)+distance(data,i,j)+distance(data,j,1)
                                   for i,j in combinations(range(2,n+1), 2)))
    return data


def distance(data, a, b):
    return data['travel_times'][f'({min(a,b)},{max(a,b)})']


def check(data, result):
    tour = result['tour']
    nodes = tour[:-1]
    edges = list(zip(nodes, tour[1:]))
    if (len(nodes) < 3 or tour[0] != data['depot'] or tour[-1] != tour[0]
            or any(type(i) is not int or not 1 <= i <= data['n'] for i in tour)
            or len(set(nodes)) != len(nodes)
            or sorted(result['visited_nodes']) != sorted(nodes)
            or sorted(map(sorted, result['edges'])) != sorted(map(sorted, edges))
            or sum(distance(data,*e) for e in edges) > data['t0']):
        raise ValueError('Invalid tour')
    value = sum(data['prizes'][str(i)] for i in nodes)
    if value != result['objective_value']:
        raise ValueError('Wrong prize')
    return value


def optimum(data):
    """Subset DP for small instances. State stores shortest path visiting mask ending at j."""
    cities = sorted(set(range(1, data['n']+1)) - {data['depot']})
    depot = data['depot']
    dp = {}
    best = -1
    for mask in range(1, 1 << len(cities)):
        members = [i for i in range(len(cities)) if mask & (1 << i)]
        for j in members:
            prev = mask ^ (1 << j)
            back = distance(data, cities[j], depot)
            cost = min((dp[prev,i]+distance(data,cities[i],cities[j])
                        for i in members if i != j), default=back)
            dp[mask,j] = cost
            if prev and cost + back <= data['t0']:
                best = max(best, sum(data['prizes'][str(cities[i])] for i in members))
    return best


@lru_cache
def cases(start):
    return [(d, optimum(d)) for d in map(instance, range(start, start+30))]


def ratios(params, start):
    return [check(d, solve(d, 60, *params))/ref if ref else 1.0
            for d,ref in cases(start)]


def evaluate(program_path):
    try:
        params = parameters(Path(program_path).read_text())
    except ValueError:
        return {'combined_score': 0.0}
    scores = ratios(params, 0)
    return {'combined_score': sum(scores)/len(scores)}
