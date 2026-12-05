from stable_worldmodel.solver import CEMSolver

class UncachedContextCEMSolver(CEMSolver):

    def solve(self, info_dict, init_action=None):
        original_get_cost = self.model.get_cost

        def get_cost_without_static_cache(current_info, candidates):
            for name in ('_init_cached_info', '_goal_cached_info'):
                if hasattr(self.model, name):
                    delattr(self.model, name)
            return original_get_cost(current_info, candidates)
        self.model.get_cost = get_cost_without_static_cache
        try:
            return super().solve(info_dict, init_action=init_action)
        finally:
            self.model.get_cost = original_get_cost
            for name in ('_init_cached_info', '_goal_cached_info'):
                if hasattr(self.model, name):
                    delattr(self.model, name)
