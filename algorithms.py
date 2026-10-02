import numpy as np
import torch.optim as optim
import copy
from nets import NN, GNN, normalize_init
from peft_nets import apply_peft
from typing import Optional
from config import *

class UCBalg:
    def __init__(self, net: str, feat_dim: int, num_nodes: int, num_mlp_layers: int = 1, alg_lambda: float = 1,
                 exploration_coef: float = 1, neuron_per_layer: int = 100,
                 complete_cov_mat: bool = False, lr: float = 1e-3,
                 random_state=None, nn_aggr_feat: bool = True,
                 train_from_scratch: bool = False, verbose: bool = True,
                 max_train_steps: int = 1000, min_train_steps: int = 0,
                 early_stop_loss: float = 1e-4, early_stop_rel_impr: float = 1e-3,
                 reuse_optimizer: bool = False, weight_decay: float = 0.0,
                 path: Optional[str] = None, scan_indexer=None, scan_apply_to: str = 'both', **kwargs):

        if net == 'NN':
            self.func = NN(input_dim=feat_dim * num_nodes, depth=num_mlp_layers, width=neuron_per_layer, aggr_feats=nn_aggr_feat).to(device)
        elif net == 'GNN':
            self.func = GNN(input_dim=feat_dim, depth=num_mlp_layers, width=neuron_per_layer, aggr_feats=nn_aggr_feat).to(device)
        else:
            raise NotImplementedError

        self._rds = np.random if random_state is None else random_state
        self.alg_lambda = alg_lambda  # lambda regularization for the algorithm
        self.num_net_params = sum(p.numel() for p in self.func.parameters() if p.requires_grad)
        self.U = alg_lambda * torch.ones((self.num_net_params,)).to(device)
        self.U_inv_small = None
        self.exploration_coef = exploration_coef
        self.neuron_per_layer = neuron_per_layer
        self.train_from_scratch = train_from_scratch

        self.complete_cov_mat = complete_cov_mat  # if true, the complete covariance matrix is considered. Otherwise, just the diagonal.
        self.lr = lr

        self.verbose = verbose

        # Training-control knobs (useful for scratch vs fine-tune comparisons)
        self.max_train_steps = int(max_train_steps)
        self.min_train_steps = int(min_train_steps)
        self.early_stop_loss = float(early_stop_loss)
        self.early_stop_rel_impr = float(early_stop_rel_impr)
        self.reuse_optimizer = bool(reuse_optimizer)
        self.weight_decay = float(weight_decay)
        self._optimizer = None

        if path is None:
            self.path = 'trained_models/{}_{}dim_{}L_{}m_{:.3e}beta_{:.1e}sigma'.format(net, feat_dim, num_mlp_layers,
                                                                                        neuron_per_layer,
                                                                                        self.exploration_coef,
                                                                                        self.alg_lambda)
        else:
            self.path = path

        self.G = None

    def get_infogain(self):
        kernel_matrix = self.U - self.alg_lambda * torch.ones((self.num_net_params,)).to(device)
        return 0.5 * np.log(torch.prod(1 + kernel_matrix / self.alg_lambda).cpu().numpy())

    def save_model(self):
        torch.save(self.func, self.path)

    def load_model(self):
        try:
            self.func = torch.load(self.path)
            self.func.eval()
        except:
            print('Pretrained model not found.')

    def _build_optimizer(self):
        # Default: Adam without weight decay (matching the paper's practical setup).
        # Optimize only trainable params. Identical to self.func.parameters() when nothing is
        # frozen (peft='none'); under PEFT this trains only the adapter/head params.
        params = [p for p in self.func.parameters() if p.requires_grad]
        return optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)

    def _get_optimizer(self, reset: bool = False):
        if (not self.reuse_optimizer) or (self._optimizer is None) or reset:
            self._optimizer = self._build_optimizer()
        return self._optimizer


class GnnUCB(UCBalg):  # Our main method
    # This class currently uses Woodbury's Identity. For scalability experiment, we need to use the regular gradient.
    def __init__(self, net: str,num_nodes: int, feat_dim: int, num_actions: int, action_domain: list,
                 alg_lambda: float = 1, exploration_coef: float = 1, t_intersect: int = np.inf,
                 num_mlp_layers: int = 2, neuron_per_layer: int = 128, lr: float = 1e-3,
                 nn_aggr_feat = True, train_from_scratch = False, verbose = True,
                 nn_init_lazy: bool = True, complete_cov_mat: bool = False, random_state = None, path: Optional[str] = None, scan_indexer=None, lazy_grads: bool = True,
                 peft: str = 'none', lora_rank: int = 8, lora_alpha: float = 16.0, peft_uncertainty: bool = True, **kwargs):
        super().__init__(net=net, feat_dim=feat_dim, num_mlp_layers=num_mlp_layers, alg_lambda=alg_lambda, verbose = verbose,
                         lr = lr, complete_cov_mat = complete_cov_mat, nn_aggr_feat = nn_aggr_feat, train_from_scratch = train_from_scratch, num_nodes=num_nodes,
                         exploration_coef=exploration_coef, neuron_per_layer=neuron_per_layer, random_state=random_state, path=path, **kwargs)


        # Create the network for computing gradients and subsequently variance.
        self.f0 = copy.deepcopy(self.func)
        self.f0 = normalize_init(self.f0)

        if nn_init_lazy:
            self.func = normalize_init(self.func)
            self.f0 = copy.deepcopy(self.func)

        # --- PEFT: parameter-space compression (axis 2). Default 'none' => full fine-tuning,
        # identical to the original behavior. Under PEFT we freeze the base weights so the
        # optimizer trains only a small set S, and (when peft_uncertainty) the frozen f0 used for
        # NTK features shares the same frozen set, so g and U live in |S| dims instead of ~4.2M.
        self.peft = str(peft).lower()
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.peft_uncertainty = bool(peft_uncertainty)
        if self.peft != 'none':
            self.func = apply_peft(self.func, method=self.peft, lora_rank=self.lora_rank,
                                   lora_alpha=self.lora_alpha).to(device)
            # f0 provides the (fixed) NTK features for the posterior variance.
            self.f0 = copy.deepcopy(self.func)
            if not self.peft_uncertainty:
                # Ablation: train PEFT params but measure uncertainty over ALL params.
                for p in self.f0.parameters():
                    p.requires_grad_(True)
            # Resize the NTK dimension and reset U over the (possibly reduced) trainable set of f0.
            self.num_net_params = sum(p.numel() for p in self.f0.parameters() if p.requires_grad)
            self.U = self.alg_lambda * torch.ones((self.num_net_params,)).to(device)

        if net == 'NN':
            self.name = 'NN-UCB'
        else:
            self.name = 'GNN-UCB'

        self.data = {
            'graph_indices': [],
            'rewards': []
        }

        self.num_actions = num_actions
        self.action_domain = action_domain

        # Gradient (NTK feature) storage. The f0 gradients are FIXED (f0 is frozen), so each
        # g[idx] is a constant and can be computed lazily and cached. In lazy mode we avoid
        # materializing all N gradient vectors up front (N x num_net_params ~ 72 GB at N=1M);
        # only the indices actually queried (reps + selected arms in scan 'both' mode) are
        # ever computed. Lazy mode is behavior-identical to eager — it just defers/reuses work.
        self.lazy_grads = bool(lazy_grads)
        self._grad_cache = {}
        self.init_grad_list = []
        if not self.lazy_grads:
            self.get_init_grads()

    def save_model(self):
        super().save_model()
        torch.save(self.f0, self.path + "/f0_model")

    def _compute_grad(self, idx):
        """Compute the (fixed) f0 gradient / NTK feature vector for a single action index."""
        self.f0.zero_grad()
        out = self.f0(self.action_domain[idx])
        out.backward()
        # Only trainable params carry a gradient; under PEFT the frozen base params have grad=None.
        # When nothing is frozen (peft='none') this is every parameter, i.e. unchanged behavior.
        return torch.cat([p.grad.flatten().detach() for p in self.f0.parameters() if p.requires_grad])

    def _get_grad(self, idx):
        """Return g[idx], from the eager list if present, else from a lazily-populated cache."""
        if self.init_grad_list:
            return self.init_grad_list[idx]
        g = self._grad_cache.get(idx)
        if g is None:
            g = self._compute_grad(idx)
            self._grad_cache[idx] = g
        return g

    def get_init_grads(self):
        # Eager path (lazy_grads=False): precompute and store gradients for ALL actions.
        for graph in self.action_domain:
            self.f0.zero_grad()
            out = self.f0(graph)
            out.backward()
            g = torch.cat([p.grad.flatten().detach() for p in self.f0.parameters() if p.requires_grad])
            self.init_grad_list.append(g)

    # def get_small_cov(self, g: np.ndarray):
    #     # Need to check square root. In any case, it is an issue of scaling - sweeping over beta properly would work.
    #     k_xx = g.dot(g)
    #     k_xy = torch.matmul(g.reshape(1, -1), self.G.T)
    #     k_xy = torch.matmul(k_xy, self.U_inv_small)
    #     k_xy = torch.matmul(k_xy, torch.matmul(self.G, g.reshape(-1, 1)))
    #     final_val = k_xx - k_xy
    #     return final_val

    def add_data(self, indices, rewards):
        # add the new observations, only if it didn't exist already
        for idx, reward in zip(indices, rewards):
            #if idx not in self.data['graph_indices']: #TODO: uncomment?
            self.data['graph_indices'].append(idx)
            self.data['rewards'].append(reward)

            #g_to_add = self.init_grad_list[idx]
            if self.complete_cov_mat:
                raise NotImplementedError
                # if self.G is None:
                #     self.G = g_to_add.reshape(1, -1) / np.sqrt(self.neuron_per_layer)
                # else:
                #     self.G = torch.cat((self.G, g_to_add.reshape(1, -1) / np.sqrt(self.neuron_per_layer)), dim=0)
                #
                # kernel_matrix = torch.matmul(self.G, self.G.t())
                # self.U_inv_small = torch.inverse(
                #     torch.diag(torch.ones(self.G.shape[0]).to(device) * self.alg_lambda) + kernel_matrix)
            else:
                g_idx = self._get_grad(idx)
                self.U += g_idx * g_idx / self.neuron_per_layer  # U is diagonal

    def select(self):
        ucbs = []
        for ix in range(self.num_actions):
            post_mean = self.func(self.action_domain[ix])
            g = self._get_grad(ix)
            if self.complete_cov_mat:
                raise NotImplementedError
                # if self.G is None:
                #     post_var = torch.sqrt(torch.sum(self.exploration_coef * g * g / self.U / self.neuron_per_layer))
                # else:
                #     post_var = np.sqrt(self.exploration_coef) * torch.sqrt(
                #         self.get_small_cov(g / np.sqrt(self.neuron_per_layer)))
            else:
                # Use Approximate Covariance.
                post_var = torch.sqrt(torch.sum( g * g / self.U) / self.neuron_per_layer)
            ucbs.append(post_mean.item() + np.sqrt(self.exploration_coef) * post_var.item())
        ix = np.argmax(ucbs)
        return ix

    def explore(self):
        ix = self._rds.choice(range(self.num_actions))
        return ix

    def exploit(self):
        if len(self.data['rewards'])>0:
            list_ix = np.argmax(self.data['rewards'])
            ix = self.data['graph_indices'][list_ix]
            return ix
        else:
            return self.explore()

    def best_predicted(self):
        means = []
        for ix in range(self.num_actions):
            post_mean = self.func(self.action_domain[ix])
            means.append(post_mean.item())
        ix = np.argmax(means)
        return ix

    def get_post_var(self, idx):
        g = self._get_grad(idx)
        if self.complete_cov_mat:
            raise NotImplementedError
        else:
            return torch.sqrt(torch.sum(g * g / self.U ) / self.neuron_per_layer).item()

    def get_post_mean(self, idx):
        return self.func(self.action_domain[idx]).item()

    def pretrain(self, pre_train_data):
        optimizer = optim.Adam(self.func.parameters(), lr=self.lr, weight_decay=self.alg_lambda/100)
        self.data['graph_indices'].extend(pre_train_data['graph_indices'])
        self.data['rewards'].extend(pre_train_data['rewards'])
        index = list(np.arange(len(self.data['graph_indices'])))
        length = len(index)
        np.random.shuffle(index)
        cnt = 0
        tot_loss = 0
        while True:
            epoch_loss = 0
            for ix in index:
                label = self.data['rewards'][ix]
                optimizer.zero_grad()
                #delta = self.func(self.action_domain[self.data['graph_indices'][ix]]).to(device)- torch.tensor(label).to(device)
                pred = self.func(self.action_domain[self.data['graph_indices'][ix]]).to(device)
                label_tensor = torch.tensor(label, dtype=torch.float32, device=device)
                delta = pred - label_tensor
                loss = delta * delta
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                tot_loss += loss.item()
                cnt += 1
                if cnt >= 100:  # train each epoch for J \leq 1000
                    return tot_loss / 1000
            if epoch_loss / length <= 1e-6:  # stop training if the average loss is less than 0.001
                return epoch_loss / length

    def train(self):
        # If train_from_scratch=True we reset the weights to the (lazy) initialization before training.
        # Otherwise, we keep the current parameters and perform incremental (fine-tune) training.
        if self.train_from_scratch:
            self.func.load_state_dict(self.f0.state_dict())
            optimizer = self._get_optimizer(reset=True)
        else:
            optimizer = self._get_optimizer(reset=False)

        index = list(np.arange(len(self.data['graph_indices'])))
        length = len(index)
        if length == 0:
            return 0.0

        # We cap the total number of GD steps per call to make scratch vs fine-tune runtime comparable.
        cnt = 0
        tot_loss = 0.0
        step_losses = []

        while True:
            epoch_loss = 0.0
            self._rds.shuffle(index)

            for ix in index:
                label = self.data['rewards'][ix]
                optimizer.zero_grad()
                pred = self.func(self.action_domain[self.data['graph_indices'][ix]]).to(device)
                label_tensor = torch.tensor(label, dtype=torch.float32, device=device)
                delta = pred - label_tensor
                loss = delta * delta
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                tot_loss += loss.item()
                step_losses.append(epoch_loss)
                cnt += 1

                if cnt >= self.max_train_steps:
                    if self.verbose:
                        print('Reached max_train_steps, stopping GD.')
                        print('The loss is', tot_loss / cnt)
                    return tot_loss / cnt

            # --- Stopping criteria (same spirit as the original implementation / paper appendix) ---
            avg_epoch_loss = epoch_loss / max(length, 1)

            # (1) Loss value threshold
            if (cnt >= self.min_train_steps) and (avg_epoch_loss <= self.early_stop_loss):
                if self.verbose:
                    print('Loss is getting small and the count is', cnt)
                    print('The loss is', avg_epoch_loss)
                return avg_epoch_loss

            # (2) Loss plateau criterion (relative change of loss decay)
            if (cnt >= self.min_train_steps) and (len(step_losses) >= 3):
                delta2 = step_losses[-2] - step_losses[-1]
                delta1 = step_losses[-3] - step_losses[-2]
                if abs(delta1) > 1e-12:
                    relative_improvement = (delta1 - delta2) / delta1
                    if relative_improvement < self.early_stop_rel_impr:
                        if self.verbose:
                            print('Loss curve is getting flat, and the count is', cnt)
                            print('The loss is', avg_epoch_loss)
                        return avg_epoch_loss


class PhasedGnnUCB(GnnUCB):
    def __init__(self, net: str,num_nodes: int, feat_dim: int, num_actions: int, action_domain: list,
                 alg_lambda: float = 1, exploration_coef: float = 1, t_intersect: int= np.inf,
                 num_mlp_layers: int = 2, neuron_per_layer: int = 128, lr: float = 1e-3,
                 nn_aggr_feat = True, train_from_scratch = False, verbose = True,
                 nn_init_lazy: bool = True, complete_cov_mat: bool = False, random_state = None, path: Optional[str] = None, scan_indexer=None, scan_apply_to: str = 'both', scan_tie_break: str = 'first', mask_revisit: bool = True, **kwargs):
        super().__init__(net = net, num_nodes = num_nodes, feat_dim = feat_dim, num_actions = num_actions, action_domain = action_domain,
        alg_lambda = alg_lambda, exploration_coef = exploration_coef,
        num_mlp_layers = num_mlp_layers, neuron_per_layer = neuron_per_layer, lr = lr,
        nn_aggr_feat = nn_aggr_feat, train_from_scratch = train_from_scratch, verbose = verbose,
        nn_init_lazy = nn_init_lazy, complete_cov_mat = complete_cov_mat, random_state = random_state, path = path, **kwargs)
        self.maximizers = [i for i in range(self.num_actions)]
        self.t_intersect = t_intersect
        self.scan_indexer = scan_indexer
        self.scan_apply_to = str(scan_apply_to).lower()
        self.scan_tie_break = str(scan_tie_break).lower()
        # Every arm ever pulled, so selection never re-picks it. Under a scan
        # approximation an arm's variance is inherited from its representative and only
        # drops once the REP is observed, so an unmasked argmax re-queries the same arm
        # forever and wastes the oracle budget. Masking is unconditional, matching the
        # reference implementation; only the (C.1) argmax is masked, scoring is untouched.
        # mask_revisit=False disables masking entirely (arms may be re-pulled), reproducing
        # the pre-masking behavior for ablation; the visited set is then never consulted.
        self.mask_revisit = bool(mask_revisit)
        self.visited = set()
        if self.scan_tie_break not in {"first", "random", "random_cluster"}:
            raise ValueError(f"scan_tie_break must be 'first', 'random' or 'random_cluster', got: {scan_tie_break}")
        if self.scan_tie_break == "random_cluster" and scan_indexer is None:
            raise ValueError("scan_tie_break='random_cluster' needs a scan_indexer (cluster assignment)")
        if net == 'NN':
            self.name = 'PhasedNN-UCB'
        else:
            self.name = 'PhasedGNN-UCB'

    def _mask_visited(self, cand) -> list:
        """
        Restrict candidate arms to those not yet pulled.

        Falls back to the full candidate set only if every candidate has already been
        visited (matching the reference: it repeats within the maximizer set rather than
        widening to the whole domain).
        """
        cand = list(cand)
        if not self.mask_revisit or not self.visited:
            return cand
        unvisited = [c for c in cand if c not in self.visited]
        return unvisited if unvisited else cand

    def _argmax_over(self, cand, values) -> int:
        """Tie-aware argmax of `values` over the candidate list `cand`."""
        vals = np.asarray([float(values[i]) for i in cand], dtype=np.float64)
        best = vals.max()
        tied = [c for c, v in zip(cand, vals) if v == best]
        if len(tied) == 1 or self.scan_tie_break == "first":
            return int(tied[0])
        return int(tied[self._rds.randint(len(tied))])

    def _mark(self, ix: int) -> int:
        """Record a pulled arm so it is masked out next round; returns ix."""
        self.visited.add(int(ix))
        return int(ix)

    def explore(self):
        """Random exploration over the full action set (matches the reference: draw from
        the whole domain, only record the pull so later selection masks it). Masking the
        draw pool here would change the RNG stream and diverge from the reference."""
        ix = int(self._rds.choice(range(self.num_actions)))
        return self._mark(ix)

    def _argmax_maximizers(self, values) -> int:
        """
        argmax of `values` over self.maximizers, with an explicit tie policy.

        Why this exists: under a scan approximation every arm mapped to the same
        representative receives a byte-identical value, so this argmax is routinely a tie
        among several arms. Python's max() resolves ties by list order, which means the
        lowest-indexed arm of the winning cluster is always chosen and the variance signal
        does no work — the same arm is then re-queried round after round.

        Under an exact full scan the values are distinct floats and ties essentially never
        occur, so this reduces to plain argmax. That asymmetry makes the tie policy a
        confound when comparing exact vs approximated runs, hence the flag:
          - "first"  : original behaviour (lowest-indexed tied arm). Default.
          - "random" : sample uniformly among the tied arms, via the algorithm's own RNG.
          - "random_cluster" : CONTROL, ignores `values` and the active set entirely: draw a
            cluster uniformly among those with an unpulled member, then a uniform unpulled
            member. Scoring/training still run so the per-round cost is unchanged.

        Ties are compared with exact equality on purpose: under nearest-rep copying the tied
        values are bit-identical copies, so no tolerance is needed or wanted.

        Already-pulled arms are masked out of the candidate pool first, so the
        byte-identical-tie pathology can no longer re-query the same cluster arm.
        """
        if self.scan_tie_break == "random_cluster":
            return self._mark(self._random_cluster_member())
        cand = self._mask_visited(self.maximizers)
        return self._mark(self._argmax_over(cand, values))

    def _random_cluster_member(self) -> int:
        """Uniform cluster (among those with an unpulled arm), then uniform unpulled member."""
        rep_of = np.asarray(self.scan_indexer.rep_of, dtype=np.int64)
        free = np.ones(self.num_actions, dtype=bool)
        if self.mask_revisit and self.visited:
            free[np.fromiter(self.visited, dtype=np.int64)] = False
        clusters = np.unique(rep_of[free])
        c = clusters[self._rds.randint(len(clusters))]
        members = np.flatnonzero(free & (rep_of == c))
        return int(members[self._rds.randint(len(members))])

    def select(self):
        """
        Select an arm with maximum posterior variance among current maximizers.

        This method implements the two scan-heavy pieces in your appendix/paper:
          - (C.1) pick next arm: argmax_{i in A_t} posterior-variance(i)
          - (C.2) update A_t (maximizers) using UCB/LCB elimination

        Scan-acceleration ablations (finetune only):
          - scan_apply_to="both": approximate BOTH (C.1) and (C.2) via graph-space representatives.
          - scan_apply_to="c1": approximate ONLY (C.1); keep (C.2) exact (full scan).
          - scan_apply_to="c2": approximate ONLY (C.2); keep (C.1) exact variance selection over maximizers.
        """
        t = len(self.data['graph_indices'])

        # --- Full scan (original) ---
        if self.scan_indexer is None:
            ucbs = []
            lcbs = []
            vars = []
            for ix in range(self.num_actions):
                post_mean = self.func(self.action_domain[ix])
                g = self._get_grad(ix)
                post_var = torch.sqrt(torch.sum(g * g / self.U) / self.neuron_per_layer)
                v = post_var.item()
                m = post_mean.item()
                vars.append(v)
                ucbs.append(m + np.sqrt(self.exploration_coef) * v)
                lcbs.append(m - np.sqrt(self.exploration_coef) * v)

            if t > self.t_intersect:
                max_lcb = np.max([lcbs[i] for i in self.maximizers])
                self.maximizers = [i for i in self.maximizers if max_lcb <= ucbs[i]]
            else:
                max_lcb = np.max(lcbs)
                self.maximizers = [i for i in range(len(ucbs)) if max_lcb <= ucbs[i]]

            return self._argmax_maximizers(vars)

        apply = getattr(self, "scan_apply_to", "both")
        apply = str(apply).lower().strip()
        if apply not in {"both", "c1", "c2"}:
            raise ValueError(f"scan_apply_to must be one of {{both,c1,c2}}, got: {apply}")

        use_c1 = apply in {"both", "c1"}
        use_c2 = apply in {"both", "c2"}

        reps = list(self.scan_indexer.reps)
        rep_of = self.scan_indexer.rep_of  # shape (num_actions,)
        sqrt_beta = float(np.sqrt(self.exploration_coef))

        def _spread(vals_at_reps: np.ndarray) -> np.ndarray:
            """
            Reconstruct a per-arm quantity from its values at the representatives: copy each
            rep's value to the arms assigned to it. `vals_at_reps` is ordered to match `reps`.
            """
            full = np.zeros(self.num_actions, dtype=np.float64)
            full[np.asarray(reps, dtype=np.int64)] = vals_at_reps
            return full[np.asarray(rep_of, dtype=np.int64)]

        # -------------------------
        # (C.2) maximizer update
        # -------------------------
        if not use_c2:
            # Exact (C.2): full scan for UCB/LCB.
            ucbs = []
            lcbs = []
            vars = []
            for ix in range(self.num_actions):
                post_mean = self.func(self.action_domain[ix])
                g = self._get_grad(ix)
                post_var = torch.sqrt(torch.sum(g * g / self.U) / self.neuron_per_layer)
                v = post_var.item()
                m = post_mean.item()
                vars.append(v)
                ucbs.append(m + sqrt_beta * v)
                lcbs.append(m - sqrt_beta * v)

            if t > self.t_intersect:
                max_lcb = max(lcbs[i] for i in self.maximizers)
                self.maximizers = [i for i in self.maximizers if max_lcb <= ucbs[i]]
            else:
                max_lcb = max(lcbs)
                self.maximizers = [i for i in range(len(ucbs)) if max_lcb <= ucbs[i]]

            # -------------------------
            # (C.1) next-arm selection
            # -------------------------
            if not use_c1:
                # Exact (C.1): max variance among maximizers.
                return self._argmax_maximizers(vars)

            # Approx (C.1): reconstruct each arm's variance from the representatives only.
            vars_arr = np.asarray(vars, dtype=np.float64)
            approx_var = _spread(vars_arr[np.asarray(reps, dtype=np.int64)])
            return self._argmax_maximizers(approx_var)

        # Approximate (C.2): evaluate mean/var only on reps, then reconstruct over the domain.
        # mean_m / var_m are compact (m,) vectors ordered to match `reps`.
        mean_m = np.zeros(len(reps), dtype=np.float64)
        var_m = np.zeros(len(reps), dtype=np.float64)
        for j, r in enumerate(reps):
            post_mean = self.func(self.action_domain[r])
            g = self._get_grad(r)
            post_var = torch.sqrt(torch.sum(g * g / self.U) / self.neuron_per_layer)
            mean_m[j] = post_mean.item()
            var_m[j] = post_var.item()

        mean_all = _spread(mean_m)
        var_all = _spread(var_m)
        ucb_all = mean_all + sqrt_beta * var_all
        lcb_all = mean_all - sqrt_beta * var_all

        # Update maximizers (approximate)
        if t > self.t_intersect:
            cand = np.asarray(self.maximizers, dtype=np.int64)
            max_lcb = float(np.max(lcb_all[cand]))
            self.maximizers = [i for i in self.maximizers if max_lcb <= ucb_all[i]]
        else:
            max_lcb = float(np.max(lcb_all))
            self.maximizers = [i for i in range(self.num_actions) if max_lcb <= ucb_all[i]]

        # -------------------------
        # (C.1) next-arm selection
        # -------------------------
        if use_c1:
            # Approx (C.1): pick by reconstructed variance.
            return self._argmax_maximizers(var_all)

        # Exact (C.1): compute variance exactly for maximizers (no GNN forward needed here).
        def _exact_var(i: int) -> float:
            g = self._get_grad(i)
            post_var = torch.sqrt(torch.sum(g * g / self.U) / self.neuron_per_layer)
            return float(post_var.item())

        cand = self._mask_visited(self.maximizers)
        ix = max(cand, key=_exact_var)
        return self._mark(ix)

