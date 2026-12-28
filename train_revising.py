"""Train a character D3PM that can revise visible characters.

Standalone companion to Revising_Character_D3PM.ipynb.
"""

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import time
import unicodedata
import uuid

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DEFAULT_RUN = 'tinystories_char_revising_5m'
DEFAULT_UPDATES = None
DEFAULT_CONFIG = dict(
    seed=42,
    source='tinystories',               # Or 'text_file' for an uploaded UTF-8 corpus.
    text_path='./my_corpus.txt',
    dataset_id='roneneldan/TinyStories',
    train_chars=20_000_000,
    val_chars=1_000_000,
    seq_len=256,
    timesteps=128,
    diffusion_kind='revising_reset_v1',
    revision_power=1.5,                # >1 adds random substitutions; keep this default first.
    auxiliary_weight=0.01,             # Small clean-character CE added to the variational loss.
    width=256,
    layers=6,
    heads=8,
    ff_multiplier=4,
    dropout=0.1,
    effective_batch=64,
    lr=3e-4,
    min_lr=3e-5,
    weight_decay=0.01,
    warmup_updates=200,
    grad_clip=1.0,
    eval_every=500,
    eval_batches=16,
    eval_batch=32,
    preview_every=1000,
    save_every_updates=500,
    save_every_seconds=300,
    keep_latest=3,
)


FORMAT_VERSION = 1


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def publish_payload(folder, stem, payload, metadata=None):
    """Write locally, copy under a temporary name, verify, then publish the manifest."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (stem + '.pt')
    partial = folder / (stem + '.pt.part')
    manifest_path = folder / (stem + '.json')
    with tempfile.TemporaryDirectory(prefix='chard3pm-save-') as temporary:
        local = Path(temporary) / 'payload.pt'
        torch.save(payload, local)
        checksum = sha256_file(local)
        size = local.stat().st_size
        shutil.copyfile(local, partial)
        if partial.stat().st_size != size or sha256_file(partial) != checksum:
            raise IOError('Checkpoint copy did not pass verification; previous snapshots are intact.')
        os.replace(partial, destination)
    manifest = dict(format_version=FORMAT_VERSION, file=destination.name,
                    bytes=size, sha256=checksum, created_ns=time.time_ns())
    manifest.update(metadata or {})
    manifest_partial = folder / (stem + '.json.part')
    manifest_partial.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    os.replace(manifest_partial, manifest_path)
    return manifest_path


def read_payload(manifest_path):
    manifest_path = Path(manifest_path)
    info = json.loads(manifest_path.read_text(encoding='utf-8'))
    if info['format_version'] != FORMAT_VERSION:
        raise ValueError('Unsupported artifact version.')
    filename = info['file']
    if Path(filename).name != filename or not filename.endswith('.pt'):
        raise ValueError('Invalid payload filename.')
    source = manifest_path.parent / filename
    if source.stat().st_size != info['bytes']:
        raise IOError('Size mismatch: ' + str(source))
    with tempfile.TemporaryDirectory(prefix='chard3pm-load-') as temporary:
        local = Path(temporary) / 'payload.pt'
        shutil.copyfile(source, local)
        if sha256_file(local) != info['sha256']:
            raise IOError('Checksum mismatch: ' + str(source))
        payload = torch.load(local, map_location='cpu', weights_only=True)
    return payload, info


class CheckpointStore:
    def __init__(self, run_dir, keep_latest=3):
        self.folder = Path(run_dir) / 'checkpoints'
        self.folder.mkdir(parents=True, exist_ok=True)
        self.keep_latest = keep_latest

    def records(self):
        records = []
        for path in self.folder.glob('step_*.json'):
            try:
                info = json.loads(path.read_text(encoding='utf-8'))
                assert isinstance(info['step'], int) and info['step'] >= 0
                assert isinstance(info['created_ns'], int)
                records.append((path, info))
            except Exception as error:
                print('Ignoring invalid manifest:', path.name, str(error))
        return sorted(records, key=lambda row: (row[1]['step'], row[1]['created_ns']), reverse=True)

    def load(self, which='latest'):
        assert which in ('latest', 'best')
        records = self.records()
        if which == 'best':
            records = sorted(
                [row for row in records if row[1].get('validation_bpc') is not None],
                key=lambda row: row[1]['validation_bpc'])
            if not records:
                print('No evaluated best snapshot yet; using latest.')
                return self.load('latest')
        for path, info in records:
            try:
                state, _ = read_payload(path)
                required = {'model', 'optimizer', 'scheduler', 'scaler', 'rng', 'batch_rng',
                            'cfg', 'vocab', 'data_fingerprint', 'step', 'total_steps', 'format_version'}
                if not required.issubset(state) or state['format_version'] != FORMAT_VERSION:
                    raise ValueError('Incomplete or unsupported training state.')
                if state['step'] != info['step']:
                    raise ValueError('Checkpoint/manifest step mismatch.')
                print(f"Loaded {which}: update {state['step']:,} — {path.with_suffix('.pt')}")
                return state
            except Exception as error:
                print('Recovery: skipping', path.name, '—', str(error))
        if list(self.folder.glob('step_*.json')):
            raise RuntimeError('Existing checkpoints could not be loaded. Repair the folder or choose a NEW RUN_NAME; refusing to restart silently.')
        print('No complete checkpoint found. This is a fresh run.')
        return None

    def save(self, state, validation_bpc=None):
        stem = f"step_{state['step']:09d}_{time.time_ns()}_{uuid.uuid4().hex[:6]}"
        path = publish_payload(self.folder, stem, state, dict(
            step=state['step'], validation_bpc=validation_bpc))
        records = self.records()
        retained = {p for p, _ in records[:self.keep_latest]}
        evaluated = [row for row in records if row[1].get('validation_bpc') is not None]
        if evaluated:
            retained.add(min(evaluated, key=lambda row: row[1]['validation_bpc'])[0])
        for old_path, info in records:
            if old_path not in retained:
                try:
                    # Remove completion marker first, so interrupted cleanup cannot advertise a missing file.
                    old_path.unlink()
                    (self.folder / info['file']).unlink(missing_ok=True)
                except OSError as error:
                    print('Old snapshot cleanup deferred:', error)
        print(f"Saved update {state['step']:,} to {path.with_suffix('.pt')}")
        return path


def normalize_text(text):
    text = unicodedata.normalize('NFC', text)
    text = text.translate(str.maketrans({'“': '"', '”': '"', '‘': "'", '’': "'",
                                         '–': '-', '—': '-', '\u00a0': ' '}))
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[^\S\n]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def collect_stories(rows, target_chars, excluded, seed):
    stories, seen, total = [], set(excluded), 0
    for row in rows:
        story = normalize_text(row['text'])
        if not story:
            continue
        digest = hashlib.sha256(story.encode('utf-8')).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        stories.append(story)
        total += len(story) + 2
        if len(stories) % 2000 == 0:
            print(f'Collected {len(stories):,} stories / {total:,} characters')
        if total >= target_chars:
            break
    if total < target_chars:
        raise ValueError(f'Dataset exhausted at {total:,} characters; requested {target_chars:,}.')
    random.Random(seed).shuffle(stories)
    return '\n\n'.join(stories), seen


def data_spec(config):
    keys = ('source', 'text_path', 'dataset_id', 'train_chars', 'val_chars', 'seed', 'seq_len')
    spec = {key: config[key] for key in keys}
    if config.get('dataset_revision'):
        spec['dataset_revision'] = config['dataset_revision']
    return spec


def encode_text(text, vocab):
    stoi = {char: index for index, char in enumerate(vocab)}
    unknown = sum(char not in stoi for char in text)
    values = np.fromiter((stoi.get(char, stoi['?']) for char in text), dtype=np.int32, count=len(text))
    return torch.from_numpy(values), unknown


def build_data_payload(train_text, val_text, config, provenance):
    if min(len(train_text), len(val_text)) < config['seq_len']:
        raise ValueError('Both data splits must contain at least seq_len characters.')
    vocab = sorted(set(train_text) | {'?'})
    train_ids, _ = encode_text(train_text, vocab)
    val_ids, unknown = encode_text(val_text, vocab)
    identity = hashlib.sha256()
    identity.update(train_text.encode('utf-8'))
    identity.update(b'\x00VALIDATION\x00')
    identity.update(val_text.encode('utf-8'))
    return dict(train=train_ids, val=val_ids, vocab=vocab, spec=data_spec(config),
                fingerprint=identity.hexdigest(), provenance=provenance,
                val_unknown=unknown, train_text=train_text)


def prepare_data(config, directory):
    manifest = Path(directory) / 'data' / 'corpus.json'
    if manifest.exists():
        payload, _ = read_payload(manifest)
        if payload['spec'] != data_spec(config):
            raise ValueError('Cached data settings differ. Choose a new --run-name for changed data.')
        print('Using verified cached corpus.')
        return payload

    if config['source'] == 'tinystories':
        from datasets import load_dataset
        from huggingface_hub import HfApi
        revision = config.get('dataset_revision') or HfApi().dataset_info(config['dataset_id']).sha
        def stream(split):
            return load_dataset(config['dataset_id'], revision=revision, split=split,
                                data_files={'train': 'data/train-*.parquet', 'validation': 'data/validation-*.parquet'},
                                streaming=True).shuffle(seed=config['seed'], buffer_size=1000)
        val_text, val_hashes = collect_stories(stream('validation'), config['val_chars'], set(), config['seed'] + 1)
        train_text, _ = collect_stories(stream('train'), config['train_chars'], val_hashes, config['seed'])
        provenance = dict(dataset=config['dataset_id'], revision=revision)
    elif config['source'] in ('text_file', 'smoke'):
        if config['source'] == 'smoke':
            text = 'Once upon a time, there was a little cat. The cat liked to play. ' * 20
        else:
            text = normalize_text(Path(config['text_path']).read_text(encoding='utf-8'))
        split = int(len(text) * 0.9)
        train_text, val_text = text[:split], text[split:]
        provenance = dict(file=Path(config['text_path']).name,
                          sha256=hashlib.sha256(text.encode('utf-8')).hexdigest())
    else:
        raise ValueError('Unknown corpus source.')
    payload = build_data_payload(train_text, val_text, config, provenance)
    publish_payload(manifest.parent, 'corpus', payload)
    return payload


def draw_batch(tokens, batch_size, length, generator, target_device):
    offsets = torch.randint(len(tokens) - length + 1, (batch_size,), generator=generator)
    indices = offsets[:, None] + torch.arange(length)[None, :]
    return tokens[indices].to(device=target_device, dtype=torch.long)


def decode_tokens(ids, vocab, mask_id):
    return ''.join('▮' if int(i) == mask_id else vocab[int(i)] for i in ids)


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        frequencies = torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2 - 1))
        self.register_buffer('frequencies', frequencies, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        angles = t.float()[:, None] * self.frequencies[None, :]
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=-1))


class TransformerBlock(nn.Module):
    def __init__(self, width, heads, ff_multiplier, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.attn_out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff_in = nn.Linear(width, width * ff_multiplier)
        self.ff_out = nn.Linear(width * ff_multiplier, width)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        attention = attention.transpose(1, 2).reshape(batch, length, width)
        x = x + F.dropout(self.attn_out(attention), p=self.dropout, training=self.training)
        hidden = F.gelu(self.ff_in(self.norm2(x)))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return x + F.dropout(self.ff_out(hidden), p=self.dropout, training=self.training)


class CharacterD3PM(nn.Module):
    def __init__(self, clean_vocab_size, config):
        super().__init__()
        width = config['width']
        self.timesteps = config['timesteps']
        self.revision_power = config['revision_power']
        if self.timesteps < 2 or self.revision_power <= 1:
            raise ValueError('Revising diffusion requires timesteps >= 2 and revision_power > 1.')
        assert width >= 4 and width % 2 == 0 and width % config['heads'] == 0
        self.seq_len = config['seq_len']
        self.mask_id = clean_vocab_size
        self.token = nn.Embedding(clean_vocab_size + 1, width)
        self.position = nn.Embedding(self.seq_len, width)
        self.time = TimeEmbedding(width)
        self.dropout = config['dropout']
        self.blocks = nn.ModuleList([
            TransformerBlock(width, config['heads'], config['ff_multiplier'], config['dropout'])
            for _ in range(config['layers'])])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, clean_vocab_size)
        self.apply(self._initialize)
        # Keep the initial residual stream scale stable as layers accumulate.
        for block in self.blocks:
            nn.init.normal_(block.attn_out.weight, std=0.02 / math.sqrt(2 * config['layers']))
            nn.init.normal_(block.ff_out.weight, std=0.02 / math.sqrt(2 * config['layers']))

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, x_t, t):
        assert x_t.ndim == 2 and x_t.shape[1] <= self.seq_len
        positions = torch.arange(x_t.shape[1], device=x_t.device)
        x = self.token(x_t) + self.position(positions)[None] + self.time(t)[:, None]
        x = F.dropout(x, p=self.dropout, training=self.training)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def noise_coefficients(t, timesteps, mask_id, revision_power=1.5):
    """Qbar_t = a_t I + 1 v_t^T, with the final entry of v reserved for MASK."""
    s = (1.0 - t.float() / timesteps).clamp(0.0, 1.0)
    a = s.pow(revision_power)
    uniform = (s - a).clamp_min(0) / mask_id
    v = torch.cat([uniform[:, None].expand(-1, mask_id), (1 - s)[:, None]], dim=-1)
    return a, v


def q_sample(x0, t, timesteps, mask_id, generator=None, revision_power=1.5):
    a, _ = noise_coefficients(t, timesteps, mask_id, revision_power)
    visible_probability = 1.0 - t.float()[:, None] / timesteps
    draw = torch.rand(x0.shape, device=x0.device, generator=generator)
    replacements = torch.randint(mask_id, x0.shape, device=x0.device, generator=generator)
    xt = torch.where(draw < a[:, None], x0, replacements)
    return xt.masked_fill(draw >= visible_probability, mask_id)


def posterior_terms(xt, t, timesteps, mask_id, revision_power):
    a, v = noise_coefficients(t, timesteps, mask_id, revision_power)
    previous_a, previous_v = noise_coefficients(t - 1, timesteps, mask_id, revision_power)
    retain = a / previous_a.clamp_min(1e-30)
    reset = (v - retain[:, None] * previous_v).clamp_min(0)
    observed = F.one_hot(xt, mask_id + 1).float()
    # For each candidate previous state y, likelihood Q_t[y, observed x_t].
    likelihood = reset.gather(1, xt)[:, :, None] + retain[:, None, None] * observed
    denominator = v.gather(1, xt)[:, :, None] + a[:, None, None] * observed[..., :mask_id]
    return previous_a, previous_v, likelihood, denominator


def reverse_probabilities(clean_probs, xt, t, timesteps, mask_id, revision_power=1.5):
    previous_a, previous_v, likelihood, denominator = posterior_terms(
        xt, t, timesteps, mask_id, revision_power)
    # Each x0 posterior has its own denominator BEFORE mixing, which matters here.
    weights = clean_probs.float() / denominator.clamp_min(1e-30)
    mixture = previous_a[:, None, None] * F.pad(weights, (0, 1))
    mixture = mixture + previous_v[:, None, :] * weights.sum(-1, keepdim=True)
    probabilities = mixture * likelihood
    probabilities = probabilities / probabilities.sum(-1, keepdim=True).clamp_min(1e-30)
    # At t=1 each exact posterior is delta(x0), so the mixture is exactly p_theta(x0).
    return torch.where((t == 1)[:, None, None], F.pad(clean_probs.float(), (0, 1)), probabilities)


def weighted_d3pm_loss(logits, x0, xt, t, timesteps, mask_id,
                       revision_power=1.5, auxiliary_weight=0.01):
    logits = logits.float()
    ce = F.cross_entropy(logits.transpose(1, 2), x0, reduction='none')
    p = reverse_probabilities(logits.softmax(-1), xt, t, timesteps, mask_id, revision_power)
    previous_a, previous_v, likelihood, _ = posterior_terms(
        xt, t, timesteps, mask_id, revision_power)
    q = previous_a[:, None, None] * F.one_hot(x0, mask_id + 1).float() + previous_v[:, None, :]
    q = q * likelihood
    q = q / q.sum(-1, keepdim=True).clamp_min(1e-30)
    kl = (q * (q.clamp_min(1e-30).log() - p.clamp_min(1e-30).log())).sum(-1)
    bound = timesteps * torch.where((t == 1)[:, None], ce, kl).mean()
    return bound + auxiliary_weight * ce.mean(), ce, xt.ne(x0)


@torch.no_grad()
def reverse_step(model, xt, t, generator, temperature=1.0, fixed_mask=None):
    if not 1 <= t <= model.timesteps or temperature <= 0:
        raise ValueError('Invalid reverse timestep or temperature.')
    time_ids = torch.full((len(xt),), t, device=xt.device, dtype=torch.long)
    logits = model(xt, time_ids).float()
    clean_probs = (logits / temperature).softmax(-1)
    probabilities = reverse_probabilities(
        clean_probs, xt, time_ids, model.timesteps, model.mask_id, model.revision_power)
    # Supplied prompt tokens are external conditioning, including at the all-MASK endpoint.
    # Their reverse distribution is a point mass; do not sample an undefined terminal posterior.
    if fixed_mask is not None:
        probabilities = torch.where(fixed_mask[..., None],
                                    F.one_hot(xt, model.mask_id + 1).float(), probabilities)
    return torch.multinomial(probabilities.reshape(-1, model.mask_id + 1), 1,
                             generator=generator).reshape_as(xt)


@torch.no_grad()
def sample(model, config, target_device, batch_size=1, seed=123, temperature=1.0,
           template=None, snapshots=10, start_t=None, freeze_visible=True, return_stats=False):
    if temperature <= 0 or snapshots < 1:
        raise ValueError('temperature and snapshots must be positive.')
    start_t = config['timesteps'] if start_t is None else int(start_t)
    if not 1 <= start_t <= config['timesteps']:
        raise ValueError('start_t must be between 1 and timesteps.')
    if config['timesteps'] != model.timesteps or config['revision_power'] != model.revision_power:
        raise ValueError('Sampling configuration does not match the loaded model.')
    if template is None and start_t != config['timesteps']:
        raise ValueError('A partial-noise start requires an explicit template.')
    generator = torch.Generator(device=target_device).manual_seed(seed)
    was_training = model.training
    model.eval()
    try:
        if template is None:
            canvas = torch.full((batch_size, config['seq_len']), model.mask_id,
                                dtype=torch.long, device=target_device)
        else:
            canvas = template.to(device=target_device, dtype=torch.long).clone()
            if canvas.ndim == 1:
                canvas = canvas.unsqueeze(0)
            if canvas.ndim != 2 or not 0 < canvas.shape[1] <= config['seq_len']:
                raise ValueError('Invalid template shape or length.')
            if ((canvas < 0) | (canvas > model.mask_id)).any():
                raise ValueError('Template contains an invalid character ID.')
        fixed = canvas.ne(model.mask_id) if freeze_visible else torch.zeros_like(canvas, dtype=torch.bool)
        if start_t == config['timesteps'] and (canvas.ne(model.mask_id) & ~fixed).any():
            raise ValueError('Editable visible text needs start_t < timesteps; the terminal prior is all MASK.')
        fixed_values = canvas.clone()
        frames = [(start_t, canvas.cpu().clone())]
        snapshot_steps = set(np.linspace(0, start_t, snapshots + 1, dtype=int).tolist())
        counters = []
        for t in range(start_t, 0, -1):
            previous = canvas
            with torch.autocast(device_type=target_device.type, dtype=torch.float16,
                                enabled=target_device.type == 'cuda'):
                canvas = reverse_step(model, previous, t, generator, temperature, fixed_mask=fixed)
            canvas[fixed] = fixed_values[fixed]
            if return_stats:
                before_mask, after_mask = previous.eq(model.mask_id), canvas.eq(model.mask_id)
                counters.append(torch.stack([
                    (before_mask & ~after_mask).sum(),
                    (~before_mask & after_mask).sum(),
                    (~before_mask & ~after_mask & canvas.ne(previous)).sum(),
                    after_mask.sum()]))
            if t - 1 in snapshot_steps:
                frames.append((t - 1, canvas.cpu().clone()))
        assert not canvas.eq(model.mask_id).any(), 'Reverse process left unresolved masks.'
        result = (canvas.cpu(), frames)
        if return_stats:
            rows = torch.stack(counters).cpu().tolist()
            stats = [dict(t=start_t - i, revealed=r[0], remasked=r[1], replaced=r[2], masks_left=r[3])
                     for i, r in enumerate(rows)]
            return (*result, stats)
        return result
    finally:
        model.train(was_training)


def show_trajectory(frames, alphabet, mask_id):
    for t, tokens in frames:
        print(f't={t:3d}  {decode_tokens(tokens[0], alphabet, mask_id)}')


def capture_rng():
    numpy_state = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=(numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                       int(numpy_state[3]), float(numpy_state[4])),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    name, keys, position, has_gaussian, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gaussian, cached))
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state['cuda']:
        if len(state['cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state['cuda'])
        else:
            print('GPU count changed: resumed weights/optimizer; CUDA RNG cannot be reproduced exactly.')


@contextlib.contextmanager
def isolated_rng(seed):
    state = capture_rng()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        restore_rng(state)


def learning_rate_factor(update, total, warmup, minimum_ratio):
    warmup = min(warmup, max(1, total // 10))
    if update < warmup:
        return (update + 1) / warmup
    progress = min(1.0, (update - warmup) / max(1, total - warmup))
    return minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    def __init__(self, config, corpus, target_device, total_steps, micro_batch):
        self.cfg = copy.deepcopy(config)
        self.data, self.device = corpus, target_device
        self.total_steps = int(total_steps)
        self.micro_batch = int(micro_batch)
        if self.total_steps < 1 or self.cfg['effective_batch'] % self.micro_batch:
            raise ValueError('total_steps must be positive and microbatch must divide effective_batch.')
        self.model = CharacterD3PM(len(corpus['vocab']), config).to(target_device)
        matrices, vectors = [], []
        for parameter in self.model.parameters():
            (matrices if parameter.ndim >= 2 else vectors).append(parameter)
        self.optimizer = torch.optim.AdamW(
            [{'params': matrices, 'weight_decay': config['weight_decay']},
             {'params': vectors, 'weight_decay': 0.0}],
            lr=config['lr'], betas=(0.9, 0.999))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda update: learning_rate_factor(
                update, self.total_steps, config['warmup_updates'], config['min_lr'] / config['lr']))
        self.scaler = torch.amp.GradScaler('cuda', enabled=target_device.type == 'cuda')
        self.batch_rng = torch.Generator().manual_seed(config['seed'] + 11)
        self.step = 0
        self.best_bpc = float('inf')
        self.elapsed_seconds = 0.0
        self.history = []
        self.tokens_seen = 0

    def train_update(self):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accum = self.cfg['effective_batch'] // self.micro_batch
        total_loss = 0.0
        for _ in range(accum):
            x0 = draw_batch(self.data['train'], self.micro_batch, self.cfg['seq_len'], self.batch_rng, self.device)
            t = torch.randint(1, self.cfg['timesteps'] + 1, (len(x0),), device=self.device)
            xt = q_sample(x0, t, self.cfg['timesteps'], self.model.mask_id, revision_power=self.cfg['revision_power'])
            with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                enabled=self.device.type == 'cuda'):
                logits = self.model(xt, t)
                loss, _, _ = weighted_d3pm_loss(logits, x0, xt, t, self.cfg['timesteps'], self.model.mask_id,
                                                revision_power=self.cfg['revision_power'], auxiliary_weight=self.cfg['auxiliary_weight'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss. The previous complete checkpoint remains available.')
            self.scaler.scale(loss / accum).backward()
            total_loss += float(loss.detach()) / accum
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg['grad_clip'])
        if not self.scaler.is_enabled() and not torch.isfinite(grad_norm):
            raise FloatingPointError('Non-finite gradients.')
        old_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        succeeded = self.scaler.get_scale() >= old_scale
        if succeeded:
            self.scheduler.step()
            self.step += 1
            self.tokens_seen += self.cfg['effective_batch'] * self.cfg['seq_len']
        self.optimizer.zero_grad(set_to_none=True)
        return total_loss, succeeded

    @torch.no_grad()
    def evaluate(self, batches=None, diagnostics=True):
        batches = self.cfg['eval_batches'] if batches is None else batches
        batch_size = min(self.cfg['eval_batch'], self.micro_batch)
        was_training = self.model.training
        self.model.eval()
        try:
            with isolated_rng(2026):
                generator = torch.Generator().manual_seed(2026)
                losses = []
                for _ in range(batches):
                    x0 = draw_batch(self.data['val'], batch_size, self.cfg['seq_len'], generator, self.device)
                    t = torch.randint(1, self.cfg['timesteps'] + 1, (batch_size,), device=self.device)
                    xt = q_sample(x0, t, self.cfg['timesteps'], self.model.mask_id, revision_power=self.cfg['revision_power'])
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                        enabled=self.device.type == 'cuda'):
                        loss, _, _ = weighted_d3pm_loss(self.model(xt, t), x0, xt, t,
                                                      self.cfg['timesteps'], self.model.mask_id,
                                                      revision_power=self.cfg['revision_power'], auxiliary_weight=0.0)
                    losses.append(float(loss))
                result = dict(bound_bpc=float(np.mean(losses) / math.log(2)),
                              mc_standard_error_bpc=float(np.std(losses, ddof=1) / math.sqrt(len(losses)) / math.log(2)) if len(losses) > 1 else 0.0)
                if diagnostics:
                    levels = {}
                    for fraction in (0.0625, 0.25, 0.5, 0.75, 1.0):
                        t_value = max(1, round(fraction * self.cfg['timesteps']))
                        totals = {name: [0.0, 0, 0] for name in ('masked', 'wrong_visible', 'correct_visible')}
                        for _ in range(2):
                            x0 = draw_batch(self.data['val'], batch_size, self.cfg['seq_len'], generator, self.device)
                            t = torch.full((batch_size,), t_value, device=self.device, dtype=torch.long)
                            xt = q_sample(x0, t, self.cfg['timesteps'], self.model.mask_id,
                                          revision_power=self.cfg['revision_power'])
                            with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                                enabled=self.device.type == 'cuda'):
                                logits = self.model(xt, t)
                            ce = F.cross_entropy(logits.float().transpose(1, 2), x0, reduction='none')
                            selections = dict(masked=xt.eq(self.model.mask_id),
                                              wrong_visible=xt.ne(self.model.mask_id) & xt.ne(x0),
                                              correct_visible=xt.eq(x0))
                            for name, selection in selections.items():
                                totals[name][0] += float(ce[selection].sum())
                                totals[name][1] += int((logits.argmax(-1).eq(x0) & selection).sum())
                                totals[name][2] += int(selection.sum())
                        levels[f't={t_value}/{self.cfg["timesteps"]}'] = {
                            name: dict(ce_nats=ce / count if count else None,
                                       accuracy=correct / count if count else None, count=count)
                            for name, (ce, correct, count) in totals.items()}
                    result['noise_levels'] = levels
                return result
        finally:
            self.model.train(was_training)

    def state_dict(self):
        return dict(format_version=FORMAT_VERSION, cfg=self.cfg, vocab=self.data['vocab'],
                    data_fingerprint=self.data['fingerprint'], model=self.model.state_dict(),
                    optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                    scaler=self.scaler.state_dict(), rng=capture_rng(), batch_rng=self.batch_rng.get_state(),
                    step=self.step, total_steps=self.total_steps, best_bpc=self.best_bpc,
                    elapsed_seconds=self.elapsed_seconds, history=self.history, tokens_seen=self.tokens_seen)

    def load_state_dict(self, state):
        if (state['cfg'] != self.cfg or state['vocab'] != self.data['vocab'] or
                state['data_fingerprint'] != self.data['fingerprint'] or
                state['total_steps'] != self.total_steps):
            raise ValueError('Resume state does not match this model, schedule, vocabulary or corpus.')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        if state['scaler'] or not self.scaler.is_enabled():
            self.scaler.load_state_dict(state['scaler'])
        else:
            print('This checkpoint used full precision; starting a fresh CUDA gradient scaler.')
        self.step, self.best_bpc = state['step'], state['best_bpc']
        self.elapsed_seconds = state['elapsed_seconds']
        self.history = copy.deepcopy(state['history'])
        self.tokens_seen = state['tokens_seen']
        self.batch_rng.set_state(state['batch_rng'])
        restore_rng(state['rng'])


def sanity_checks(target_device):
    with isolated_rng(7):
        toy_cfg = dict(seq_len=16, width=32, layers=1, heads=4, ff_multiplier=2,
                       dropout=0.0, timesteps=8, revision_power=1.5)
        toy = CharacterD3PM(4, toy_cfg).to(target_device)
        x0 = (torch.arange(16, device=target_device) % 4)[None].repeat(4, 1)
        T = toy_cfg['timesteps']
        assert torch.equal(q_sample(x0, torch.zeros(4, device=target_device), T, 4), x0)
        assert q_sample(x0, torch.full((4,), T, device=target_device), T, 4).eq(4).all()
        optimizer = torch.optim.AdamW(toy.parameters(), lr=0.01, weight_decay=0.0)
        for _ in range(120):
            t = torch.randint(1, T + 1, (4,), device=target_device)
            xt = q_sample(x0, t, T, 4)
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = weighted_d3pm_loss(toy(xt, t), x0, xt, t, T, 4)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
        t = torch.full((4,), T // 2, dtype=torch.long, device=target_device)
        xt = q_sample(x0, t, T, 4)
        ce = F.cross_entropy(toy(xt, t).float().transpose(1, 2), x0)
        assert float(ce.detach()) < 0.2, f'Tiny-batch overfit failed: {float(ce.detach()):.3f}'
        frozen = torch.full_like(x0[0], 4)
        frozen[::3] = x0[0, ::3]
        completed, _ = sample(toy, toy_cfg, target_device, template=frozen)
        assert not completed.eq(4).any()
        assert torch.equal(completed[0, ::3], x0[0, ::3].cpu())
        # A visible input must have positive reverse probability of re-masking AND replacement.
        p = reverse_probabilities(torch.full((1, 1, 4), 0.25, device=target_device),
                                  torch.zeros((1, 1), dtype=torch.long, device=target_device),
                                  torch.tensor([4], device=target_device), T, 4)
        assert p[0, 0, 4] > 0 and p[0, 0, 1] > 0
    print('Checks passed: endpoints, finite gradients, toy overfit, revisable characters, fixed prompts and no final masks.')


def benchmark_training(config, corpus, target_device, requested_microbatch):
    microbatch = min(requested_microbatch, config['effective_batch'])
    if config['effective_batch'] % microbatch:
        raise ValueError('MICRO_BATCH must divide effective_batch (for example 64, 32, 16, 8).')
    while True:
        trial = None
        try:
            with isolated_rng(config['seed']):
                trial = Trainer(config, corpus, target_device, total_steps=1000, micro_batch=microbatch)
                for _ in range(3):
                    trial.train_update()
                if target_device.type == 'cuda':
                    torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(10):
                    trial.train_update()
                if target_device.type == 'cuda':
                    torch.cuda.synchronize()
                seconds = (time.perf_counter() - start) / 10
            print(f'Benchmark: {seconds:.3f} seconds/update; microbatch={microbatch}; effective batch={config["effective_batch"]}.')
            return seconds, microbatch
        except torch.cuda.OutOfMemoryError:
            if target_device.type != 'cuda' or microbatch == 1:
                raise
            microbatch //= 2
            while config['effective_batch'] % microbatch:
                microbatch -= 1
            print('Reducing microbatch after GPU out-of-memory:', microbatch)
        finally:
            del trial
            if target_device.type == 'cuda':
                torch.cuda.empty_cache()


def train_for_session(trainer, checkpoint_store, session_minutes):
    if trainer.step >= trainer.total_steps:
        print('The saved training plan is complete. Generating from the selected checkpoint.')
        return
    started = time.monotonic()
    elapsed_before = trainer.elapsed_seconds
    last_saved_time, last_saved_step = started, trainer.step
    inside_update = False
    skipped = 0

    def update_elapsed():
        trainer.elapsed_seconds = elapsed_before + time.monotonic() - started

    def save(score=None):
        nonlocal last_saved_time, last_saved_step
        update_elapsed()
        checkpoint_store.save(trainer.state_dict(), validation_bpc=score)
        last_saved_time, last_saved_step = time.monotonic(), trainer.step

    def validate():
        metrics = trainer.evaluate()
        print(f"Validation @ {trainer.step:,}: bound BPC={metrics['bound_bpc']:.3f} "
              f"(MC SE≈{metrics['mc_standard_error_bpc']:.3f})")
        update_elapsed()
        trainer.history.append(dict(step=trainer.step, elapsed_seconds=trainer.elapsed_seconds, **metrics))
        improved = metrics['bound_bpc'] < trainer.best_bpc
        if improved:
            trainer.best_bpc = metrics['bound_bpc']
            save(metrics['bound_bpc'])
        return improved

    try:
        if not trainer.history:
            validate()
        while trainer.step < trainer.total_steps:
            if time.monotonic() - started >= session_minutes * 60:
                print('Session time budget reached; saving before stopping.')
                break
            inside_update = True
            loss, succeeded = trainer.train_update()
            inside_update = False
            if not succeeded:
                skipped += 1
                if skipped >= 20:
                    raise FloatingPointError('20 consecutive AMP updates were skipped. Resume after checking numerical stability.')
                continue
            skipped = 0
            if trainer.step % 50 == 0 or trainer.step == 1:
                print(f"Update {trainer.step:,}/{trainer.total_steps:,} | loss {loss:.3f} | "
                      f"lr {trainer.optimizer.param_groups[0]['lr']:.2e} | "
                      f"session {(time.monotonic() - started)/60:.1f} min")
            if trainer.step % trainer.cfg['eval_every'] == 0:
                validate()
            # Check save deadlines before potentially expensive sampling previews.
            if (trainer.step - last_saved_step >= trainer.cfg['save_every_updates'] or
                    time.monotonic() - last_saved_time >= trainer.cfg['save_every_seconds']):
                save()
            if trainer.step % trainer.cfg['preview_every'] == 0:
                _, frames = sample(trainer.model, trainer.cfg, trainer.device, seed=123, snapshots=8)
                show_trajectory(frames, trainer.data['vocab'], trainer.model.mask_id)
        if not trainer.history or trainer.history[-1]['step'] != trainer.step:
            validate()
        if last_saved_step != trainer.step:
            save()
        print(f'Run stopped cleanly at update {trainer.step:,}; planned total {trainer.total_steps:,}.')
    except KeyboardInterrupt:
        if inside_update:
            print('Interrupted during an update. Its state is not published; restart from the last completed checkpoint.')
        else:
            print('Interrupted between updates; saving completed progress.')
            save()
        raise
    except Exception:
        if not inside_update:
            try:
                save()
            except Exception as save_error:
                print('Emergency save failed:', save_error, 'Previous complete snapshots remain available.')
        raise


def check_model(config):
    if config.get('diffusion_kind') != 'revising_reset_v1':
        raise ValueError('This run belongs to a different model. Choose another --run-name.')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('character_d3pm_runs'))
    parser.add_argument('--run-name', help=f'Run folder (default: {DEFAULT_RUN}).')
    parser.add_argument('--updates', type=int, help='Total optimizer updates for a new run.')
    parser.add_argument('--minutes', type=float, default=135, help='Time limit per session.')
    parser.add_argument('--micro-batch', type=int, help='Must divide the effective batch size.')
    parser.add_argument('--text', type=Path, help='Use a UTF-8 text file with a 90/10 split.')
    parser.add_argument('--dataset-revision', help='Pin the TinyStories dataset revision for a new run.')
    parser.add_argument('--smoke', action='store_true', help='Run a tiny offline CPU experiment.')
    parser.add_argument('--sample-only', action='store_true', help='Load a checkpoint without training.')
    parser.add_argument('--checkpoint', choices=('best', 'latest'), default='best')
    parser.add_argument('--prefix', default='', help='Keep this prefix fixed when generating.')
    parser.add_argument('--seed', type=int, default=123, help='Generation seed.')
    parser.add_argument('--temperature', type=float, default=1.0)
    args = parser.parse_args()
    if args.dataset_revision and (args.text or args.smoke):
        parser.error('--dataset-revision requires TinyStories.')
    if args.run_name is None:
        args.run_name = DEFAULT_RUN + ('_smoke' if args.smoke else '')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_name):
        parser.error('Use only letters, digits, underscores and hyphens in --run-name.')
    if args.updates is not None and args.updates < 1:
        parser.error('--updates must be positive.')
    if args.micro_batch is not None and args.micro_batch < 1:
        parser.error('--micro-batch must be positive.')
    if not all(math.isfinite(x) and x > 0 for x in (args.minutes, args.temperature)):
        parser.error('--minutes and --temperature must be finite and positive.')
    return args


def new_config(args):
    config = copy.deepcopy(DEFAULT_CONFIG)
    if args.dataset_revision:
        config['dataset_revision'] = args.dataset_revision
    if args.smoke:
        config.update(seq_len=32, width=32, layers=1, heads=4, effective_batch=4,
                      eval_batch=4, eval_batches=2, eval_every=1, warmup_updates=1)
        config['timesteps'] = 8
        if args.text is None:
            config.update(source='smoke', text_path='smoke.txt')
    if args.text is not None:
        config.update(source='text_file', text_path=str(args.text.resolve()))
    return config


def train(args, run_dir, store, device):
    state = store.load('latest')
    if state is None:
        config = new_config(args)
        updates = args.updates or (2 if args.smoke else DEFAULT_UPDATES)
        if device.type == 'cpu' and (updates is None or updates > 100):
            raise ValueError('Use a CUDA GPU for full runs. For a CPU check use --smoke or --updates 1.')
    else:
        check_model(state['cfg'])
        config = state['cfg']
        updates = state['total_steps']
        if args.updates is not None and args.updates != updates:
            raise ValueError(f'Saved plan has {updates} updates. Use a new --run-name to change it.')
        if args.text is not None and str(args.text.resolve()) != config['text_path']:
            raise ValueError('This run uses another corpus. Choose a new --run-name.')
        if not (run_dir / 'data' / 'corpus.json').exists():
            raise FileNotFoundError('Restore the cached corpus before resuming.')
        if args.smoke and config['seq_len'] != 32:
            raise ValueError('This is a full run. Use a separate run name for --smoke.')
        store.keep_latest = config['keep_latest']

    micro_batch = args.micro_batch or config['effective_batch']
    if config['effective_batch'] % micro_batch:
        raise ValueError('Microbatch must divide the effective batch size.')
    sanity_checks(device)
    data = prepare_data(config, run_dir)
    if args.dataset_revision and data['provenance'].get('revision') != args.dataset_revision:
        raise ValueError('The cached corpus uses a different revision.')
    if state is not None and (data['fingerprint'] != state['data_fingerprint']
                              or data['vocab'] != state['vocab']):
        raise ValueError('Checkpoint and corpus disagree.')
    if state is None or state['step'] < updates:
        if device.type == 'cuda':
            seconds, micro_batch = benchmark_training(config, data, device, micro_batch)
            if updates is None:
                updates = max(1, int(args.minutes * 60 * 0.9 / seconds))

    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    trainer = Trainer(config, data, device, updates, micro_batch)
    if state is None:
        store.save(trainer.state_dict())
    else:
        trainer.load_state_dict(state)
        del state
    print(f'Parameters: {sum(p.numel() for p in trainer.model.parameters()):,}')
    print(f'Corpus fingerprint: {data["fingerprint"]}')
    print(f'Updates: {trainer.step:,}/{updates:,}')
    train_for_session(trainer, store, args.minutes)
    if trainer.history:
        print('Last validation:', json.dumps(trainer.history[-1]))
    print(f'Characters processed: {trainer.tokens_seen:,} | elapsed: {trainer.elapsed_seconds / 60:.2f} min')


def generate(args, store, device):
    state = store.load(args.checkpoint)
    if state is None:
        raise FileNotFoundError('No checkpoint found for this run.')
    config, vocab = state['cfg'], state['vocab']
    check_model(config)
    model = CharacterD3PM(len(vocab), config).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    print(f'Sampling from update {state["step"]:,}')
    prefix, unknown = encode_text(args.prefix, vocab)
    if unknown:
        raise ValueError('The prefix contains characters outside the saved vocabulary.')
    if len(prefix) >= config['seq_len']:
        raise ValueError('The prefix must leave room for at least one generated character.')
    template = torch.full((config['seq_len'],), model.mask_id, dtype=torch.long)
    template[:len(prefix)] = prefix
    ids, _ = sample(model, config, device, template=template, seed=args.seed,
                    temperature=args.temperature, snapshots=1)
    print(decode_tokens(ids[0], vocab, model.mask_id))


def main():
    args = parse_args()
    if args.smoke:
        torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.smoke else 'cpu')
    run_dir = args.root.expanduser().resolve() / args.run_name
    print(f'Device: {device} | run: {run_dir}')
    store = CheckpointStore(run_dir, DEFAULT_CONFIG['keep_latest'])
    if not args.sample_only:
        train(args, run_dir, store, device)
    generate(args, store, device)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
