import abc
import itertools
from typing import Any
from torch import nn
from torch.nn import functional as F
from torch import optim

import numpy as np
import torch
from torch import distributions

from rob831.infrastructure import pytorch_util as ptu
from rob831.policies.base_policy import BasePolicy


class MLPPolicy(BasePolicy, nn.Module, metaclass=abc.ABCMeta):

    def __init__(self,
                 ac_dim,
                 ob_dim,
                 n_layers,
                 size,
                 discrete=False,
                 learning_rate=1e-4,
                 training=True,
                 nn_baseline=False,
                 **kwargs
                 ):
        super().__init__(**kwargs)

        # init vars
        self.ac_dim = ac_dim
        self.ob_dim = ob_dim
        self.n_layers = n_layers
        self.discrete = discrete
        self.size = size
        self.learning_rate = learning_rate
        self.training = training
        self.nn_baseline = nn_baseline

        if self.discrete:
            self.logits_na = ptu.build_mlp(
                input_size=self.ob_dim,
                output_size=self.ac_dim,
                n_layers=self.n_layers,
                size=self.size,
            )
            self.logits_na.to(ptu.device)
            self.mean_net = None
            self.logstd = None
            self.optimizer = optim.Adam(self.logits_na.parameters(),
                                        self.learning_rate)
        else:
            self.logits_na = None
            self.mean_net = ptu.build_mlp(
                input_size=self.ob_dim,
                output_size=self.ac_dim,
                n_layers=self.n_layers, 
                size=self.size,
            )
            self.mean_net.to(ptu.device)
            self.logstd = nn.Parameter(
                torch.zeros(self.ac_dim, dtype=torch.float32, device=ptu.device)
            )
            self.logstd.to(ptu.device)
            self.optimizer = optim.Adam(
                itertools.chain([self.logstd], self.mean_net.parameters()),
                self.learning_rate
            )

    ##################################

    def save(self, filepath):
        torch.save(self.state_dict(), filepath)

    ##################################

    # used to query student policy for data collection
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        if len(obs.shape) > 1:
            observation = obs
        else:
            observation = obs[None]
        observation = torch.from_numpy(observation).float().to(ptu.device)

        # stochastically sample action (we want policy to explore a bit)
        if self.discrete:
            logits = self.forward(observation)
            actions = distributions.Categorical(logits=logits).sample()
        else:
            means, stds = self.forward(observation)
            actions = means # + stds * torch.randn_like(means) 

        actions = actions.detach().cpu().numpy()
        return actions

    # update/train the student policy
    def update(self, observations: torch.FloatTensor, actions, **kwargs):
        observations = torch.as_tensor(observations, dtype=torch.float32)
        expert_actions = torch.as_tensor(actions, dtype=torch.float32)

        if self.discrete:
            loss_function = nn.CrossEntropyLoss()
            logits = self.forward(observations)
            loss = loss_function(logits, expert_actions)
        else:
            loss_function = nn.MSELoss()
            means, stds = self.forward(observations)
            actions = means # + stds * torch.randn_like(means) 
            loss = loss_function(actions, expert_actions)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss


    # This function defines the forward pass of the network.
    def forward(self, observation: torch.FloatTensor):
        if self.discrete:
            logits = self.logits_na(observation)
            return logits
        else:
            means = self.mean_net(observation)
            stds = torch.exp(self.logstd)
            return means, stds

#####################################################
#####################################################

class MLPPolicySL(MLPPolicy):
    def __init__(self, ac_dim, ob_dim, n_layers, size, **kwargs):
        super().__init__(ac_dim, ob_dim, n_layers, size, **kwargs)
        self.loss = nn.MSELoss()

    def update(
            self, observations, actions,
            adv_n=None, acs_labels_na=None, qvals=None
    ):
        # update the policy and return the loss
        loss = super().update(observations, actions)

        return {
            # You can add extra logging information here, but keep this line
            'Training Loss': ptu.to_numpy(loss),
        }