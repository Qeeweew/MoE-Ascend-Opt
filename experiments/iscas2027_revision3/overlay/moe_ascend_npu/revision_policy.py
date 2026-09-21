"""Explicit decode-frequency controller for the controlled AKMoE revision.

CPU counters exclude prefill and graph padding. All publication stays on the
replay stream; a pinned table is reused only after its previous copy completes.
The legacy controller is untouched when AKMOE_POLICY is absent.
"""
import hashlib
from collections import deque
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch


def seed_owners(default, layers, num_experts, size):
    path = os.environ.get('AKMOE_SEED_PROFILE')
    if not path:
        return default
    data = json.loads(Path(path).read_text())
    owners = [tuple(map(int, owner)) for owner in data['owners']]
    if len(owners) != size or len(set(owners)) != size:
        raise ValueError('Seed must contain exactly K distinct expert instances')
    if any(layer not in layers or not 0 <= expert < num_experts for layer, expert in owners):
        raise ValueError('Seed contains an unregistered expert')
    return owners


def _extreme_ids(ids, flat, limit, largest):
    """Select an exact deterministic prefix without sorting the whole pool."""
    if len(ids) <= limit:
        selected = ids
    else:
        values = flat[ids]
        boundary = np.partition(values, len(values)-limit if largest else limit-1)[len(values)-limit if largest else limit-1]
        selected = ids[values >= boundary] if largest else ids[values <= boundary]
    key = -flat[selected] if largest else flat[selected]
    return selected[np.lexsort((selected,key))][:limit]


def select_exchanges(scores, owners, cooldown, limit=8, hysteresis=1.10):
    """Same frequency ranking/tie rule as revision2, with bounded selection."""
    flat = np.asarray(scores).reshape(-1)
    if isinstance(owners,np.ndarray) and owners.dtype == np.bool_:
        resident = owners
    else:
        resident = np.zeros(flat.size,dtype=bool)
        resident[list(owners)] = True
    eligible = np.ones(flat.size,dtype=bool)
    eligible[list(cooldown)] = False
    candidates = _extreme_ids(np.flatnonzero(~resident & eligible),flat,limit,True)
    victims = _extreme_ids(np.flatnonzero(resident & eligible),flat,limit,False)
    result=[]
    for new,old in zip(candidates,victims):
        if flat[new] <= 0 or flat[new] <= hysteresis*flat[old]:break
        result.append((int(new),int(old)))
    return result


class Controller:
    def __init__(self, manager):
        self.m = manager
        self.mode = os.environ['AKMOE_POLICY']
        if self.mode not in ('calibrate', 'static', 'dynamic'):
            raise ValueError(self.mode)
        self.interval = int(os.environ.get('AKMOE_UPDATE_INTERVAL', '64'))
        self.tau = float(os.environ.get('AKMOE_EMA_TOKENS', '2048'))
        self.maintenance_tokens = int(os.environ.get('AKMOE_UPDATE_TOKENS','0'))
        self.pending_tokens = self.prior_valid_tokens = 0
        self.limit = min(8, manager.config.swap_per_update)
        self.layers = sorted(manager.sources)
        self.experts = manager.sources[self.layers[0]].num_experts
        self.positions = {layer: i for i, layer in enumerate(self.layers)}
        self.initial_owner_slot = dict(manager.owner_slot)
        self.initial_slot_owner = list(manager.slot_owner)
        self.resident_mask = np.zeros(len(self.layers)*self.experts,dtype=bool)
        for layer,expert in manager.owner_slot:self.resident_mask[self.positions[layer]*self.experts+expert]=True
        self.free_slots = deque(i for i,owner in enumerate(manager.slot_owner) if owner is None)
        self.inserted = {}
        self.evicted_reuse = []
        self.counts = np.zeros((len(self.layers), self.experts), dtype=np.int64)
        self.scores = np.zeros_like(self.counts, dtype=np.float64)
        seed = os.environ.get('AKMOE_SEED_PROFILE')
        if seed:
            data = json.loads(Path(seed).read_text())
            self.scores[:] = np.asarray(data['scores'])
        self.initial_scores = self.scores.copy()
        self.cooldown = {}
        self.step = self.window = self.swaps = 0
        self.graph_replays = self.eager_steps = 0
        self.total_routes = self.total_misses = 0
        self.valid_tokens = None
        self.measurement_started = False
        self.flushed = False
        self.start_flag = os.environ.get('AKMOE_START_FLAG')
        self.finish_flag = os.environ.get('AKMOE_FINISH_FLAG')
        self.control_path = os.environ.get('AKMOE_CONTROL_PATH')
        self.control_version = None
        self.trace = Path(os.environ['AKMOE_METRICS_PATH'])
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        self.table_host = manager.slot_table.cpu().pin_memory()
        self.table_numpy = self.table_host.numpy()
        self.done = torch.npu.Event()
        self.inflight = False
        self.pending_timing = None
        self.addresses = [tensor.data_ptr() for tensor in self.tensors()]
        self.host_ready = None
        self.host_owner = {}
        self.host_ready_bytes = 0
        host_count = int(os.environ.get('AKMOE_HOST_READY_EXPERTS','0'))
        if host_count:
            self.prepare_host_layouts(min(host_count,self.scores.size))
        manager.reset_capture_stats()
        self.emit({'event': 'controller', 'mode': self.mode, 'interval': self.interval,
                   'ema_token_time_constant': self.tau, 'maintenance_tokens':self.maintenance_tokens, 'swap_cap': self.limit,
                   'hysteresis': 1.1, 'cooldown_windows': 2,
                   'addresses': self.addresses,
                   'initial_owners_sha256': hashlib.sha256(json.dumps(sorted(manager.owner_slot)).encode()).hexdigest(),
                   'peak_allocated_bytes': torch.npu.max_memory_allocated(),
                   'allocated_bytes': torch.npu.memory_allocated()})

    def prepare_host_layouts(self, count):
        """Immutable bounded host cache, prepared before measured requests.

        Rank only by independent calibration frequency. Unprepared experts
        retain the identical canonical export fallback during replacement.
        """
        started=time.perf_counter_ns()
        ids=np.arange(self.scores.size)
        selected=np.lexsort((ids,-self.initial_scores.reshape(-1)))[:count]
        self.host_ready=tuple(torch.empty((count,*tensor.shape[1:]),dtype=tensor.dtype,
                                         device='cpu',pin_memory=True)
                              for tensor in self.tensors()[1:])
        batch=self.m.config.swap_per_update
        for offset in range(0,count,batch):
            subset=selected[offset:offset+batch]
            rows=[]
            for i,flat in enumerate(subset):
                layer_index,expert=divmod(int(flat),self.experts)
                layer=self.layers[layer_index]
                rows.append([layer,expert,0,-1,-1])
                self.host_owner[layer,expert]=offset+i
            plan=self.m._plan_buffer[:len(rows)]
            plan.copy_(torch.tensor(rows,dtype=torch.int64))
            self.m._cpp_scheduler.export_plan_out(plan,*tuple(t[offset:offset+len(rows)] for t in self.host_ready))
        self.host_ready_bytes=sum(t.nbytes for t in self.host_ready)
        self.emit({'event':'host_layout_preparation','experts':count,'bytes':self.host_ready_bytes,
                   'elapsed_s':(time.perf_counter_ns()-started)/1e9,
                   'selection':'calibration frequency only; immutable during measurement'})

    def replacement_sources(self, rows, record):
        """Reuse immutable pinned layouts and batch-export only cache misses."""
        absent=[(i,row) for i,row in enumerate(rows) if (row[0],row[1]) not in self.host_owner]
        fallback={index:position for position,(index,_) in enumerate(absent)}
        staging=None
        if absent:
            count=len(absent)
            plan=self.m._plan_buffer[:count]
            plan.copy_(torch.tensor([row for _,row in absent],dtype=torch.int64))
            staging=tuple(t[:count] for t in self.m._batch_staging)
            begin=time.perf_counter_ns()
            self.m._cpp_scheduler.export_plan_out(plan,*staging)
            record['export_ms']=(time.perf_counter_ns()-begin)/1e6
        else:
            record['export_ms']=0.0
        record['prepared_source_hits']=len(rows)-len(absent)
        result=[]
        for i,row in enumerate(rows):
            owner=(row[0],row[1])
            if owner in self.host_owner:
                index=self.host_owner[owner]
                result.append(tuple(t[index] for t in self.host_ready))
            else:
                result.append(tuple(t[fallback[i]] for t in staging))
        return result

    def tensors(self):
        return [self.m.slot_table, self.m.w13_cache, self.m.s13_cache,
                self.m.w2_cache, self.m.s2_cache]

    def emit(self, obj):
        with self.trace.open('a') as f:
            f.write(json.dumps(obj, separators=(',', ':')) + '\n')

    def memory_report(self):
        fields={}
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith(('VmRSS:','VmHWM:','VmLck:')):
                key,value,unit=line.split()
                fields[key.rstrip(':')+'_bytes']=int(value)*1024
        return {'host_ready_bytes':self.host_ready_bytes,
                'npu_allocated_bytes':torch.npu.memory_allocated(),
                'npu_peak_allocated_bytes':torch.npu.max_memory_allocated(),**fields}

    def before(self, valid_tokens):
        if self.control_path:
            path = Path(self.control_path)
            try:
                version = path.stat().st_mtime_ns
            except FileNotFoundError:
                version = None
            if version is not None and version != self.control_version:
                command = json.loads(path.read_text())
                self.restore_initial()
                self.mode = command['mode']
                if self.mode not in ('static','dynamic'):
                    raise ValueError(self.mode)
                self.interval = int(command['interval'])
                self.tau = float(command['tau'])
                self.maintenance_tokens = int(command.get('maintenance_tokens',0))
                self.trace = Path(command['metrics_path'])
                self.start_flag = command['start_flag']
                self.finish_flag = command['finish_flag']
                self.control_version = version
                self.emit({'event':'reset', 'case':command['case'], 'mode':self.mode,
                           'interval':self.interval, 'tau':self.tau, 'maintenance_tokens':self.maintenance_tokens,
                           'initial_owners_sha256': hashlib.sha256(json.dumps(sorted(self.m.owner_slot)).encode()).hexdigest(),
                           'initial_mapping_sha256': hashlib.sha256(self.table_host.numpy().tobytes()).hexdigest(),
                           'addresses':self.addresses, 'reset_counters':True})
        # Avoid 62 Python/C++ calls on steady, unchanged decode batch sizes.
        if valid_tokens != self.valid_tokens:
            if self.valid_tokens is not None:
                # A queued callback must finish reading the previous valid
                # length before the shared per-layer counters receive a new
                # one. Fixed-size steady decoding does not synchronize here.
                torch.npu.current_stream().synchronize()
            for source in self.m.sources.values():
                source.handle.set_valid_tokens(valid_tokens)
            self.valid_tokens = valid_tokens
        start_flag = self.start_flag
        if start_flag and not Path(start_flag).exists():
            return
        if not self.measurement_started:
            # Client-visible warmup completion may precede the last queued
            # callback. Drain it before discarding warmup counters.
            torch.npu.current_stream().synchronize()
            self.m.reset_capture_stats()
            self.measurement_started = True
            self.pending_tokens = self.prior_valid_tokens = 0
        finish_flag = self.finish_flag
        finishing = bool(finish_flag and Path(finish_flag).exists())
        if finishing and self.flushed:
            return
        if finishing:
            # Include all measured callbacks before the untimed flush replay.
            torch.npu.current_stream().synchronize()
        if not finishing:
            if getattr(self.m,'_revision_from_graph',False):self.graph_replays+=1
            else:self.eager_steps+=1
        self.step += 1
        if self.maintenance_tokens:
            # Account for the preceding measured replay, excluding the replay
            # about to launch and the final untimed flushing request.
            self.pending_tokens += self.prior_valid_tokens
            self.prior_valid_tokens = 0 if finishing else int(valid_tokens)
            if self.pending_tokens < self.maintenance_tokens and not finishing:return
        elif self.step % self.interval and not finishing:
            return
        scheduled_tokens = self.pending_tokens
        self.pending_tokens = 0
        started = time.perf_counter_ns()
        stats = np.stack([self.m.sources[layer].handle.take_routing_stats().numpy()
                          for layer in self.layers])
        collect_ms = (time.perf_counter_ns() - started) / 1e6
        counts = stats[:, :-3]
        totals, misses = stats[:, -3], stats[:, -2]
        self.counts += counts
        self.total_routes += int(totals.sum())
        self.total_misses += int(misses.sum())
        # Per-layer normalized frequency; exponential memory measured in actual
        # decoded tokens, independent of concurrency or maintenance interval.
        tokens = totals / 8.0
        alpha = np.exp(-tokens / self.tau)
        rates = counts / np.maximum(totals[:, None], 1)
        self.scores = alpha[:, None] * self.scores + (1-alpha[:, None]) * rates
        self.window += 1
        self.cooldown = {k: v-1 for k, v in self.cooldown.items() if v > 1}
        record = {'event': 'window', 'step': self.step, 'window': self.window,
                  'routes': int(totals.sum()), 'misses': int(misses.sum()),
                  'hit_rate': 1-float(misses.sum())/max(int(totals.sum()), 1),
                  'layer_routes': totals.tolist(), 'layer_misses': misses.tolist(),
                  'collect_ms': collect_ms, 'swaps': 0,
                  'scheduled_tokens':scheduled_tokens,'monotonic_ns':time.monotonic_ns()}
        if self.pending_timing is not None and self.done.query():
            start, end = self.pending_timing
            record['previous_copy_publish_ms'] = start.elapsed_time(end)
            self.pending_timing = None
        if self.mode == 'dynamic' and not finishing:
            selection_start=time.perf_counter_ns()
            plan = select_exchanges(self.scores, self.resident_mask, self.cooldown, self.limit)
            record['selection_ms']=(time.perf_counter_ns()-selection_start)/1e6
            if plan:
                self.publish(plan, record)
        if self.mode == 'calibrate':
            # Small persistent profile; no prompt text or generated text.
            profile = {'layers': self.layers, 'counts': self.counts.tolist(),
                       'routes': self.total_routes, 'steps': self.step}
            path = self.trace.with_suffix('.profile.json')
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(profile))
            temp.replace(path)
        record['control_ms'] = (time.perf_counter_ns()-started)/1e6
        record['total_swaps'] = self.swaps
        assert self.addresses == [t.data_ptr() for t in self.tensors()]
        self.emit(record)
        if finishing:
            self.flushed = True
            self.emit({'event': 'finish', 'steps': self.step, 'routes': self.total_routes,
                       'misses': self.total_misses, 'swaps': self.swaps,
                       'peak_allocated_bytes': torch.npu.max_memory_allocated(),
                       'memory':self.memory_report(),
                       'graph_replays':self.graph_replays,'eager_decode_steps':self.eager_steps,
                       'addresses_unchanged': self.addresses == [t.data_ptr() for t in self.tensors()],
                       'evicted_insertions':self.evicted_reuse,
                       'surviving_insertions':[{'flat_id':flat,'insert_step':v['step'],
                           'route_reuses':int(self.counts.reshape(-1)[flat]-v['count'])}
                           for flat,v in self.inserted.items()]})

    def restore_initial(self):
        """Reset between independent experiments, outside all timed regions.

        Drain the replay stream, restore changed initial slots and mappings,
        then clear every piece of controller history. Graphs remain captured.
        """
        m = self.m
        torch.npu.synchronize()
        changed = [(owner[0],owner[1],slot,-1,-1)
                   for slot,owner in enumerate(self.initial_slot_owner)
                   if owner is not None and m.slot_owner[slot] != owner]
        batch = m.config.swap_per_update
        for offset in range(0,len(changed),batch):
            rows=changed[offset:offset+batch]
            sources=self.replacement_sources(rows,{})
            for i,(_,_,slot,_,_) in enumerate(rows):
                for destination,source in zip(self.tensors()[1:],sources[i]):
                    destination[slot].copy_(source,non_blocking=True)
            torch.npu.synchronize()
        m.owner_slot=dict(self.initial_owner_slot)
        m.slot_owner=list(self.initial_slot_owner)
        self.table_host.fill_(-1)
        for owner,slot in m.owner_slot.items(): self.table_numpy[owner]=slot
        self.resident_mask.fill(False)
        for layer,expert in m.owner_slot:self.resident_mask[self.positions[layer]*self.experts+expert]=True
        self.free_slots=deque(i for i,owner in enumerate(m.slot_owner) if owner is None)
        self.inserted.clear();self.evicted_reuse.clear()
        self.pending_tokens=self.prior_valid_tokens=0
        m.slot_table.copy_(self.table_host,non_blocking=True)
        torch.npu.synchronize()
        m.reset_capture_stats()
        self.counts.fill(0)
        self.scores=self.initial_scores.copy()
        self.cooldown.clear()
        self.step=self.window=self.swaps=0
        self.graph_replays=self.eager_steps=0
        self.total_routes=self.total_misses=0
        self.valid_tokens=None
        self.measurement_started=self.flushed=self.inflight=False
        self.pending_timing=None

    def publish(self, exchanges, record):
        m = self.m
        if self.inflight:
            begin = time.perf_counter_ns()
            self.done.synchronize()
            record['staging_wait_ms'] = (time.perf_counter_ns()-begin)/1e6
        if len(self.free_slots) < len(exchanges):
            raise RuntimeError('Insufficient spare slots')
        rows = []
        for new, old in exchanges:
            slot=self.free_slots.popleft()
            nl, ne = divmod(new, self.experts)
            ol, oe = divmod(old, self.experts)
            rows.append([self.layers[nl], ne, slot, self.layers[ol], oe])
        count = len(rows)
        sources = self.replacement_sources(rows,record)
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record(torch.npu.current_stream())
        begin = time.perf_counter_ns()
        for i, (layer, expert, slot, vl, ve) in enumerate(rows):
            for dest, source in zip(self.tensors()[1:], sources[i]):
                dest[slot].copy_(source, non_blocking=True)
            victim = (vl, ve)
            oldslot = m.owner_slot.pop(victim)
            m.slot_owner[oldslot] = None
            self.free_slots.append(oldslot)
            m.slot_owner[slot] = (layer, expert)
            m.owner_slot[layer, expert] = slot
            self.table_numpy[vl, ve] = -1
            self.table_numpy[layer, expert] = slot
        # One fixed-address table copy replaces 2 * swaps tiny fill kernels.
        m.slot_table.copy_(self.table_host, non_blocking=True)
        end.record(torch.npu.current_stream())
        self.done.record(torch.npu.current_stream())
        self.inflight = True
        self.pending_timing = (start, end)
        flat_counts=self.counts.reshape(-1)
        reuse=[]
        for new, old in exchanges:
            self.cooldown[new] = self.cooldown[old] = 3
            self.resident_mask[old]=False;self.resident_mask[new]=True
            previous=self.inserted.pop(old,None)
            if previous is not None:
                item={'flat_id':old,'insert_step':previous['step'],'evict_step':self.step,
                      'route_reuses':int(flat_counts[old]-previous['count'])}
                self.evicted_reuse.append(item);reuse.append(item)
            self.inserted[new]={'step':self.step,'count':int(flat_counts[new])}
        record['evicted_insertions']=reuse
        record['weight_copy_bytes']=count*sum(math.prod(t.shape[1:])*t.element_size() for t in self.tensors()[1:])
        self.swaps += count
        record.update(swaps=count, plan=rows,
                      copy_publish_submit_ms=(time.perf_counter_ns()-begin)/1e6)
