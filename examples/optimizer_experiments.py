#!/usr/bin/env python
#%%
import sys
try:
    from IPython import get_ipython
    if (ip := get_ipython()) is not None:
        ip.run_line_magic('load_ext', 'autoreload')
        ip.run_line_magic('autoreload', '2')
except ImportError:
    pass

import argparse
import jax
import jax.numpy as jnp
import wandb
from data.shakespeare import load_shakespeare
from modula.atom import Linear, Embed
from modula.bond import SplitIntoHeads, MergeHeads, Rope, AttentionQK, CausalMask, Softmax, ApplyAttentionScores, GeLU
from modula.abstract import Identity
from functools import partial
from tqdm import trange
from modula.flerm import scale_by_flerm


def Attention(num_heads, d_embed, d_query, d_value, attention_scale):
    Q, K, V = (Linear(num_heads * d_query, d_embed) for _ in range(3))
    Q.name += "_Q"
    K.name += "_K"
    V.name += "_V"
    Q = SplitIntoHeads(num_heads) @ Q
    K = SplitIntoHeads(num_heads) @ K
    V = SplitIntoHeads(num_heads) @ V 
    W = Linear(d_embed, num_heads * d_value)
    W.name += "_O"
    W = W @ MergeHeads()

    AttentionScores = Softmax(attention_scale) @ CausalMask() @ AttentionQK() @ Rope(d_query) @ (Q, K)
    return W @ (1/3 * ApplyAttentionScores()) @ (V, AttentionScores)


def GPT(vocab_size, num_heads, d_embed, d_query, d_value, num_blocks, blocks_mass=5, attention_scale=1.0, final_scale=1.0, residual_scaling: bool = True):
    embed = Embed(d_embed, vocab_size)
    embed.tare()

    att = Attention(num_heads, d_embed, d_query, d_value, attention_scale)
    lin_out, lin_in = Linear(d_embed, 4*d_embed), Linear(4*d_embed, d_embed)
    lin_out.name += "_lin_out"
    lin_in.name += "_lin_in"
    mlp = lin_out @ GeLU() @ lin_in

    if residual_scaling:    
        att_block = (1-1/(2*num_blocks)) * Identity() + 1/(2*num_blocks) * att
        mlp_block = (1-1/(2*num_blocks)) * Identity() + 1/(2*num_blocks) * mlp
    else:
        att_block = Identity() + att
        mlp_block = Identity() + mlp

    blocks = (mlp_block @ att_block) ** num_blocks
    blocks.tare(absolute=blocks_mass)

    unembed = Linear(vocab_size, d_embed)
    unembed.name += "_unembed"
    out = final_scale * unembed
    return out @ blocks @ embed


def cross_entropy_loss(model, w, inputs, targets):
    logits = model(inputs, w)
    batch_indices = jnp.arange(logits.shape[0])[:, None]
    seq_indices = jnp.arange(logits.shape[1])[None, :]
    losses = -logits[batch_indices, seq_indices, targets] + jax.nn.logsumexp(logits, axis=-1)
    return losses.mean()


#%%

parser = argparse.ArgumentParser()
parser.add_argument("--context", type=int, default=64)
parser.add_argument("--batch_size", type=int, default=12)
parser.add_argument("--vocab_size", type=int, default=65)
parser.add_argument("--num_heads", type=int, default=4)
parser.add_argument("--d_embed", type=int, default=128)
parser.add_argument("--d_query", type=int, default=32)
parser.add_argument("--d_value", type=int, default=32)
parser.add_argument("--num_blocks", type=int, default=4)
parser.add_argument("--attention_scale", type=float, default=1.0)
parser.add_argument("--final_scale", type=float, default=1.0)
parser.add_argument("--lr", type=float, default=0.1)
parser.add_argument("--beta", type=float, default=0.95)
parser.add_argument("--steps", type=int, default=2001)
parser.add_argument("--log_interval", type=int, default=10)
parser.add_argument("--val_interval", type=int, default=100)
parser.add_argument("--val_iters", type=int, default=20)
parser.add_argument("--project_name", type=str, default="modula-gpt")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--dualize", type=bool, default=False)
parser.add_argument("--residual_scaling", type=bool, default=True)

if sys.argv[0].endswith("ipykernel_launcher.py"):
    args = parser.parse_args([])
else:
    args = parser.parse_args()
    wandb.init(project=args.project_name, config=args)

data = load_shakespeare(args.context, args.batch_size)
train_loader = data["train_loader"]
val_loader = data["val_loader"]

for inputs, targets in train_loader:
    break

model = GPT(
    vocab_size=args.vocab_size,
    num_heads=args.num_heads,
    d_embed=args.d_embed,
    d_query=args.d_query,
    d_value=args.d_value,
    num_blocks=args.num_blocks,
    attention_scale=args.attention_scale,
    final_scale=args.final_scale,
    residual_scaling=args.residual_scaling,
)
model.jit()

loss_and_grad = jax.jit(jax.value_and_grad(
    cross_entropy_loss, argnums=1), static_argnums=(0,))

key = jax.random.PRNGKey(args.seed)
w = tuple(model.initialize(key))

step = 0
momentum = tuple(0 * weight for weight in w)
def lr_schedule(step): return args.lr * (args.steps - step) / args.steps

@partial(jax.jit, donate_argnums=(0, 1))
def update_step(w, momentum, inputs, targets, step):
    loss, grad_w = loss_and_grad(model, w, inputs, targets)
    momentum = tuple(args.beta * m + (1 - args.beta) * g_w for m,
                        g_w in zip(momentum, grad_w))
    if args.dualize:
        d_w = model.dualize(momentum)
    else:
        d_w = momentum
    w = tuple(weight - lr_schedule(step) *
                d_weight for weight, d_weight in zip(w, d_w))
    return w, momentum, loss

@partial(jax.jit, donate_argnums=0)
def flerm_update_step(flerm_state, w, inputs, targets):
    _, grads = loss_and_grad(model, w, inputs, targets)
    if args.dualize:
        grads = tuple(model.dualize(grads))
    _, flerm_state = flerm.update(grads, flerm_state, w, inputs=inputs)
    return flerm_state

#%%

flerm = scale_by_flerm(lr_schedule(0), model, beta=args.beta)
flerm_state = flerm.init(w)

for _, (inputs, targets) in zip(trange(50), train_loader):
    flerm_state = flerm_update_step(flerm_state, w, inputs, targets)
names = model.names()
for name, fslr in zip(names, flerm_state.fslr):
    print(name, f"{float(fslr[0]):.2f}")
print("total inbetween flerm:", sum(fslr[0] for fslr in flerm_state.fslr[1:-1]))

#%%

for _, (inputs, targets) in zip(trange(args.steps), train_loader):
    w, momentum, loss = update_step(w, momentum, inputs, targets, step)

    if step % args.log_interval == 0:
        if wandb.run is not None:
            wandb.log({"train_loss": loss, "step": step,
                    "lr": lr_schedule(step)})
        print(f"Step {step}: loss {loss}")

    if step % args.val_interval == 0:
        val_losses = []
        for val_inputs, val_targets in val_loader:
            val_loss, _ = loss_and_grad(model, w, val_inputs, val_targets)
            val_losses.append(val_loss)
            if len(val_losses) >= args.val_iters:
                break
        avg_val_loss = sum(val_losses) / len(val_losses)
        if wandb.run is not None:
            wandb.log({"val_loss": avg_val_loss, "step": step})
        print(f"--> val loss {avg_val_loss}")

    step += 1
    if step >= args.steps:
        break

wandb.finish()

# %%
