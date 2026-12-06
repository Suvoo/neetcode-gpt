class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
    
        w = init
        
        for i in range(iterations):
            grad = 2*w
            w = w - learning_rate*grad
        
        return round(w,5)
