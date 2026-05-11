import numpy as np
import matplotlib.pyplot as plt
import math

NUM_SWD = 100                 
NUM_ES = 5                    
NUM_SLOTS = 1000              
V = 5e9                       
F_MAX = 1e9                   
P_MAX = 0.1                   
PHI_I = 1e3                   
PHI_J = 1e3                   
FE_MAX = 1e10                 
W_B = 5e6                     
KAPPA = 1e-27                 
TAU = 1.0                     
N0 = 1e-10                    

ARRIVAL_RATE_BASIC = 0.2e6    
ARRIVAL_RATE_INTEL = 0.4e6    
QUEUE_THRESHOLD = 5e6         
COMM_RANGE = 300.0            

ALPHA = 0.8                   
V_MEAN = np.array([2.0, 2.0]) 
SIGMA_V = 1.0                 

class SystemEnvironment:
    def __init__(self):
        self.Q = np.zeros(NUM_SWD)                           
        self.U = np.zeros((NUM_SWD, NUM_ES))                 
        
        self.pos_swd = np.random.uniform(0, 500, (NUM_SWD, 2))
        self.vel_swd = np.zeros((NUM_SWD, 2))
        self.pos_es = np.array([[100, 100], [400, 100], [250, 250], [100, 400], [400, 400]])
        
        self.server_connections = np.random.randint(0, NUM_ES, NUM_SWD)
        self.p_transmit = np.zeros(NUM_SWD)                  
        
        self.history_energy = []
        self.history_queue = []

    def update_mobility(self):
        W = np.random.normal(0, 1, (NUM_SWD, 2))
        
        self.vel_swd = ALPHA * self.vel_swd + (1 - ALPHA) * V_MEAN + SIGMA_V * math.sqrt(1 - ALPHA**2) * W
        
        self.pos_swd = self.pos_swd + self.vel_swd * TAU
        
        for i in range(NUM_SWD):
            for dim in range(2):
                if self.pos_swd[i, dim] < 0:
                    self.pos_swd[i, dim] = -self.pos_swd[i, dim]
                    self.vel_swd[i, dim] = -self.vel_swd[i, dim]
                elif self.pos_swd[i, dim] > 500:
                    self.pos_swd[i, dim] = 500 - (self.pos_swd[i, dim] - 500)
                    self.vel_swd[i, dim] = -self.vel_swd[i, dim]

    def calculate_channel_gains(self):
        gains = np.zeros((NUM_SWD, NUM_ES))
        for i in range(NUM_SWD):
            for j in range(NUM_ES):
                dist = np.linalg.norm(self.pos_swd[i] - self.pos_es[j])
                dist = max(dist, 1.0) 
                gains[i, j] = 1e-4 / (dist ** 2)
        return gains

    def lightweight_server_selection(self, i, gains):
        current_server = self.server_connections[i]
        server_backlog = np.sum(self.U[:, current_server])
        dist_to_current = np.linalg.norm(self.pos_swd[i] - self.pos_es[current_server])
        
        if server_backlog > QUEUE_THRESHOLD or dist_to_current > COMM_RANGE:
            best_server = current_server
            min_backlog = float('inf')
            
            for j in range(NUM_ES):
                dist = np.linalg.norm(self.pos_swd[i] - self.pos_es[j])
                if dist <= COMM_RANGE: 
                    backlog_j = np.sum(self.U[:, j])
                    if backlog_j < min_backlog:
                        min_backlog = backlog_j
                        best_server = j
            
            if min_backlog == float('inf'):
                best_server = np.argmin([np.linalg.norm(self.pos_swd[i] - self.pos_es[j]) for j in range(NUM_ES)])
                
            self.server_connections[i] = best_server
            
        return self.server_connections[i]

    def run_simulation(self):
        for t in range(NUM_SLOTS):
            total_energy_t = 0
            
            self.update_mobility()
            gains = self.calculate_channel_gains()
            
            A_b = np.maximum(np.random.normal(ARRIVAL_RATE_BASIC, 0.05e6, NUM_SWD), 0)
            A_c = np.maximum(np.random.normal(ARRIVAL_RATE_INTEL, 0.1e6, NUM_SWD), 0)
            A = A_b + A_c 
            
            C_local = np.zeros(NUM_SWD)
            D_offload = np.zeros(NUM_SWD)
            C_edge = np.zeros((NUM_SWD, NUM_ES))
            
            J_interf = np.zeros(NUM_SWD)
            for j in range(NUM_ES):
                users_j = np.where(self.server_connections == j)[0]
                if len(users_j) > 0:
                    sorted_users = sorted(users_j, key=lambda x: gains[x, j], reverse=True)
                    for idx, user_i in enumerate(sorted_users):
                        interference = 0
                        for user_n in sorted_users[idx+1:]:
                            interference += gains[user_n, j] * self.p_transmit[user_n]
                        J_interf[user_i] = interference

            for i in range(NUM_SWD):
                j = self.lightweight_server_selection(i, gains)
                
                c_val = gains[i, j] / (J_interf[i] + N0)
                
                if self.Q[i] > 0:
                    f_opt = math.sqrt((self.Q[i] * TAU) / (3 * V * PHI_I * KAPPA))
                    f_i = min(F_MAX, f_opt)
                else:
                    f_i = 0
                C_local[i] = (TAU * f_i) / PHI_I
                energy_local = KAPPA * (f_i ** 3)
                
                a = V * TAU
                b = (self.U[i, j] - self.Q[i]) * W_B * TAU
                
                p_i = 0
                if b < 0:
                    p_opt = (-b) / (a * math.log(2)) - (1 / c_val)
                    p_i = min(P_MAX, max(0, p_opt))
                else:
                    p_i = 0
                
                self.p_transmit[i] = p_i 
                
                R_i = W_B * math.log2(1 + c_val * p_i)
                D_offload[i] = R_i * TAU
                energy_offload = p_i * TAU
                total_energy_t += (energy_local + energy_offload)
                
            for j in range(NUM_ES):
                connected_users = np.where(self.server_connections == j)[0]
                if len(connected_users) == 0:
                    continue
                
                users_sorted = sorted(connected_users, key=lambda x: self.U[x, j], reverse=True)
                
                remaining_f_edge = FE_MAX
                for u in users_sorted:
                    if self.U[u, j] <= 0:
                        continue
                    required_f = (self.U[u, j] * PHI_J) / TAU
                    allocated_f = min(remaining_f_edge, required_f)
                    C_edge[u, j] = (TAU * allocated_f) / PHI_J
                    remaining_f_edge -= allocated_f
                    if remaining_f_edge <= 0:
                        break
                        
            for i in range(NUM_SWD):
                self.Q[i] = max(self.Q[i] + A[i] - C_local[i] - D_offload[i], 0)
                
                current_j = self.server_connections[i]
                self.U[i, current_j] = max(self.U[i, current_j] + D_offload[i] - C_edge[i, current_j], 0)
                
            self.history_energy.append(total_energy_t)
            total_queue = np.sum(self.Q) + np.sum(self.U)
            self.history_queue.append(total_queue)
            


if __name__ == "__main__":
    env = SystemEnvironment()
    env.run_simulation()
    print("ending")
