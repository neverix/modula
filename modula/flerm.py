# https://arxiv.org/abs/2502.17405
import jax
import jax.numpy as jnp
from optax._src import base
import optax
from typing import NamedTuple
import chex

class FlermState(NamedTuple):
    ema_z2: base.Updates
    ema_zzt: base.Updates
    ema_ztz: base.Updates
    count: chex.Array
    
    @property
    def fslr(self):
        return jax.tree.map(lambda x, y, z: (x * y / z) ** 0.5 if x.ndim == 2 else z ** 0.5, self.ema_zzt, self.ema_ztz, self.ema_z2)

def scale_by_flerm(
    learning_rate: base.ScalarOrSchedule,
    model,
    beta: float = 0.95,
    eps: float = 1e-8,
    warmup_steps: int = 100,
    estimate_every: int = 100
) -> base.GradientTransformationExtraArgs:
    def init_fn(params):
        return FlermState(
            ema_z2=jax.tree.map(lambda x: jnp.ones_like(x, shape=(1,)), params),
            ema_zzt=jax.tree.map(lambda x: jnp.ones_like(x, shape=(1,)), params),
            ema_ztz=jax.tree.map(lambda x: jnp.ones_like(x, shape=(1,)), params),
            count=jnp.zeros([], jnp.int32)
        )
    
    @jax.grad
    def results_proj_grad(params, inputs):
        result = model(inputs, params)
        result_proj = (result * jax.random.normal(jax.random.key(0), result.shape)).sum()
        return result_proj
    
    def update_fn(updates, state, params, *, inputs):
        grads = results_proj_grad(params, inputs)
        
        if callable(learning_rate):
            update_size = learning_rate(state.count)
        else:
            update_size = learning_rate
        z = jax.tree.map(lambda x, y: x * y / update_size, grads, updates)
        
        ema_z2 = jax.tree.map(lambda x, y: beta * x + (1 - beta) * (y ** 2).sum(), state.ema_z2, z)
        ema_zzt = jax.tree.map(lambda x, y: beta * x + (1 - beta) * (y.sum(axis=0) ** 2).sum() if x.ndim == 2 else x, state.ema_zzt, z)
        ema_ztz = jax.tree.map(lambda x, y: beta * x + (1 - beta) * (y.sum(axis=1) ** 2).sum() if x.ndim == 2 else x, state.ema_ztz, z)
        
        new_state = FlermState(ema_z2, ema_zzt, ema_ztz, state.count + 1)
        
        updates = jax.tree.map(lambda x, y: x / y, updates, new_state.fslr)
        
        return updates, new_state
    
    return base.GradientTransformationExtraArgs(init_fn, update_fn)