class Value:
    def __init__(self, data, _children=()):
        self.data = data
        self.grad = 0.0
        # _prev will store the parent boxes. We use a 'set' to avoid duplicates.
        self._prev = set(_children)
        self._backward = lambda : None

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    # Teach our box how to handle the '+' sign
    def __add__(self, other):
        # 1. Calculate the new math answer
        out_data = self.data + other.data
        
        # 2. Create a new child box, and pass 'self' and 'other' as its parents!
        out_box = Value(out_data, _children=(self, other))
         # New internal function: defines how gradients flow backward
        def _backward_step():
            # The parents accumulate the gradient from the child box
            self.grad += 1.0 * out_box.grad
            other.grad += 1.0 * out_box.grad
        # Save this backward function onto the output box
        out_box._backward = _backward_step
        # 3. Return the new box
        return out_box
    def backward(self):
        # 1. Create an empty list to hold our ordered family tree
        topo = []
        visited = set()

        # 2. Define a helper function to crawl through the history graph
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                # Look at all parents of the current box first
                for child in v._prev:
                    build_topo(child)
                # Once all parents are explored, add this box to the list
                topo.append(v)

        # 3. Start building the list from the current box (the final answer)
        build_topo(self)
        
        # Base case: the derivative of the final output with respect to itself is ALWAYS 1.0
        self.grad = 1.0
        
        # NEW STEP: Walk through the list in reverse order (Child down to Grandparents)
        for node in reversed(topo):
            node._backward()


# 1. Forward Pass (Project 1 & 2)
a = Value(4.0)
b = Value(5.0)
c = Value(2.0)
print("Testing a:", a)

# Equation: d = a + b + c
d = a + b
e = d + c

# 2. Backward Pass (Project 3 & 4)
e.backward()

# 3. Print out the results to verify!
print(f"Final output data (4 + 5 + 2): {e.data}")
print(f"Gradient of a: {a.grad}")  # Expected: 1.0
print(f"Gradient of b: {b.grad}")  # Expected: 1.0
print(f"Gradient of c: {c.grad}")  # Expected: 1.0
print(f"Gradient of d: {d.grad}")
print(f"Gradient of e: {e.grad}")