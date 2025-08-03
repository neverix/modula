#!/usr/bin/env python

import jax
import jax.numpy as jnp
import fire
import wandb
from data.shakespeare import load_shakespeare
from modula.atom import Linear, Embed
from modula.bond import SplitIntoHeads, MergeHeads, Rope, AttentionQK, CausalMask, Softmax, ApplyAttentionScores, GeLU
from modula.abstract import Identity
from functools import partial
from tqdm import trange
from modula.flerm import scale_by_flerm


def Attention(num_heads, d_embed, d_query, d_value, attention_scale):
    Q = SplitIntoHeads(num_heads) @ Linear(num_heads * d_query, d_embed)
    K = SplitIntoHeads(num_heads) @ Linear(num_heads * d_query, d_embed)
    V = SplitIntoHeads(num_heads) @ Linear(num_heads * d_value, d_embed)
    W = Linear(d_embed, num_heads * d_value) @ MergeHeads()

    AttentionScores = Softmax(attention_scale) @ CausalMask() @ AttentionQK() @ Rope(d_query) @ (Q, K)
    return W @ (1/3 * ApplyAttentionScores()) @ (V, AttentionScores)


def GPT(vocab_size, num_heads, d_embed, d_query, d_value, num_blocks, blocks_mass=5, attention_scale=1.0, final_scale=1.0):
    embed = Embed(d_embed, vocab_size)
    embed.tare()

    att = Attention(num_heads, d_embed, d_query, d_value, attention_scale)
    mlp = Linear(d_embed, 4*d_embed) @ GeLU() @ Linear(4*d_embed, d_embed)

    att_block = (1-1/(2*num_blocks)) * Identity() + 1/(2*num_blocks) * att
    mlp_block = (1-1/(2*num_blocks)) * Identity() + 1/(2*num_blocks) * mlp

    blocks = (mlp_block @ att_block) ** num_blocks
    blocks.tare(absolute=blocks_mass)

    out = final_scale * Linear(vocab_size, d_embed)
    return out @ blocks @ embed


def cross_entropy_loss(model, w, inputs, targets):
    logits = model(inputs, w)
    batch_indices = jnp.arange(logits.shape[0])[:, None]
    seq_indices = jnp.arange(logits.shape[1])[None, :]
    losses = -logits[batch_indices, seq_indices, targets] + jax.nn.logsumexp(logits, axis=-1)
    return losses.mean()


def main(
    context=64,
    batch_size=12,
    vocab_size=65,
    num_heads=4,
    d_embed=128,
    d_query=32,
    d_value=32,
    num_blocks=4,
    attention_scale=1,
    final_scale=1,
    lr=0.1,
    beta=0.95,
    steps=2001,
    log_interval=10,
    val_interval=100,
    val_iters=20,
    project_name="modula-gpt",
    seed=0,
    dualize=True,
):
    wandb.init(project=project_name, config=locals())
    
    data = load_shakespeare(context, batch_size)
    train_loader = data["train_loader"]
    val_loader = data["val_loader"]

    for inputs, targets in train_loader:
        break

    model = GPT(
        vocab_size=vocab_size,
        num_heads=num_heads,
        d_embed=d_embed,
        d_query=d_query,
        d_value=d_value,
        num_blocks=num_blocks,
        attention_scale=attention_scale,
        final_scale=final_scale,
    )
    model.jit()

    loss_and_grad = jax.jit(jax.value_and_grad(cross_entropy_loss, argnums=1), static_argnums=(0,))

    key = jax.random.PRNGKey(seed)
    w = tuple(model.initialize(key))

    step = 0
    momentum = tuple(0 * weight for weight in w)
    lr_schedule = lambda step: lr * (steps - step) / steps
    
    @partial(jax.jit, donate_argnums=(0, 1))
    def update_step(w, momentum, inputs, targets, step):
        loss, grad_w = loss_and_grad(model, w, inputs, targets)
        momentum = tuple(beta * m + (1 - beta) * g_w for m, g_w in zip(momentum, grad_w))
        if dualize:
            d_w = model.dualize(momentum)
        else:
            d_w = momentum
        w = tuple(weight - lr_schedule(step) * d_weight for weight, d_weight in zip(w, d_w))
        return w, momentum, loss
    
    flerm = scale_by_flerm(lr_schedule(0), model, beta=beta)
    flerm_state = flerm.init(w)
    
    @partial(jax.jit, donate_argnums=0)
    def flerm_update_step(flerm_state, w, inputs, targets):
        _, grads = loss_and_grad(model, w, inputs, targets)
        if dualize:
            grads = tuple(model.dualize(grads))
        _, flerm_state = flerm.update(grads, flerm_state, w, inputs=inputs)
        return flerm_state
    
    for _, (inputs, targets) in zip(trange(50), train_loader):
        flerm_state = flerm_update_step(flerm_state, w, inputs, targets)
    names = model.names()
    for name, fslr in zip(names, flerm_state.fslr):
        print(name, float(fslr[0]))
    exit()
    
    for inputs, targets in train_loader:
        w, momentum, loss = update_step(w, momentum, inputs, targets, step)

        if step % log_interval == 0:
            wandb.log({"train_loss": loss, "step": step, "lr": lr_schedule(step)})
            print(f"Step {step}: loss {loss}")
        
        if step % val_interval == 0:
            val_losses = []
            for val_inputs, val_targets in val_loader:
                val_loss, _ = loss_and_grad(model, w, val_inputs, val_targets)
                val_losses.append(val_loss)
                if len(val_losses) >= val_iters:
                    break
            avg_val_loss = sum(val_losses) / len(val_losses)
            wandb.log({"val_loss": avg_val_loss, "step": step})
            print(f"--> val loss {avg_val_loss}")

        step += 1
        if step >= steps:
            break

    wandb.finish()


if __name__ == "__main__":
    fire.Fire(main)
