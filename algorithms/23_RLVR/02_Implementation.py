import re

class MathVerifier:
    """
    A deterministic verifier for arithmetic problems.
    Simulating the 'Compiler' or 'Judge' in RLVR.
    """
    def __init__(self):
        pass
    
    def check(self, problem, solution_text):
        """
        Extracts the final answer from solution text and compares with ground truth.
        Problem: "2 + 2"
        Solution: "Thinking... 2+2 is 4. The answer is \boxed{4}."
        """
        # 1. Solve Ground Truth
        try:
            ground_truth = eval(problem)
        except:
            return 0.0 # Invalid problem
            
        # 2. Extract Answer (Looking for \boxed{x})
        match = re.search(r'\\boxed\{(\d+)\}', solution_text)
        if match:
            student_answer = int(match.group(1))
            if student_answer == ground_truth:
                return 1.0 # Perfect!
            else:
                return -1.0 # Wrong answer
        else:
            return -0.5 # Format error (No boxed answer)

class ReasoningEnvironment:
    def __init__(self):
        self.verifier = MathVerifier()
        self.problems = ["15 + 27", "10 * 5", "100 - 1", "12 / 4"]
    
    def sample_problem(self):
        import random
        return random.choice(self.problems)
    
    def get_reward(self, problem, completion):
        return self.verifier.check(problem, completion)

# Mocking the Training Loop
if __name__ == "__main__":
    env = ReasoningEnvironment()
    
    # Correct Case
    prob = "15 + 27"
    response_good = "Let's think step by step. 10+20=30. 5+7=12. 30+12=42. The answer is \\boxed{42}."
    reward_good = env.get_reward(prob, response_good)
    print(f"Problem: {prob}")
    print(f"Response: {response_good}")
    print(f"Reward: {reward_good} (Verified)\n")
    
    # Incorrect Case
    response_bad = "It is 40. \\boxed{40}"
    reward_bad = env.get_reward(prob, response_bad)
    print(f"Response: {response_bad}")
    print(f"Reward: {reward_bad} (Verified)\n")
    
    # Format Error
    response_ugly = "I think it is 42"
    reward_ugly = env.get_reward(prob, response_ugly)
    print(f"Response: {response_ugly}")
    print(f"Reward: {reward_ugly} (Format Error)")
