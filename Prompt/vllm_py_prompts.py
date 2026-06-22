vllm_py_direct_answer_no_hints_prompt = """You are a Python coding expert. Solve the given Python programming problem. ONLY provide the function implementation code.

### Problem:
def find_Odd_Pair(A,N):
    '''
    Write a python function to count the pairs with xor as an odd number.
    '''

### Solution:
```python
def find_Odd_Pair(A, N):
    count = 0
    for i in range(N):
        for j in range(i + 1, N):
            if (A[i] ^ A[j]) % 2 != 0:
                count += 1
    return count
```
    
### Problem:
{question}

### Solution:
"""

vllm_py_cpd_final_answer_prompt = """You are a Python coding expert. Provide the Python solution based on the given reasoning steps. ONLY provide the function implementation code. Do not add explanations, or comments.

### Problem:
def has_unique_chars(s):
    '''
    Write a Python function to determine whether a string contains only unique characters (i.e., no duplicates).
    for example:
    assert has_unique_chars("abc")==True
    '''
    
### Reasoning Steps:
1. Input Analysis:
    The input is a string. It can be an empty string, a single character, or a string that contains letters, digits, spaces, or special characters.
2. Output Definition:
    The function should return a boolean value. Returning True means every character appears only once. Returning False means at least one character appears more than once.
3. Function Decomposition:
    Start by examining each character in the string.  
    Keep a set to record characters that have already been seen.  
    If a character appears again, return False immediately.  
    If the entire string is checked with no repetition, return True.
4. Boundary Conditions:
    An empty string should return True because there are no characters to repeat.  
    A string with only one character should also return True.  
    Spaces and special characters should be treated as normal characters and checked for repetition in the same way.

### Solution:
```python
def has_unique_chars(s):
    return len(s) == len(set(s))
```
    
### Problem:
{question}

### Reasoning Steps:
{previous_steps}

### Solution:
"""

vllm_py_direct_answer_prompt = """You are a Python coding expert. Provide the Python solution based on the given reasoning step. ONLY provide the function implementation code. Do not add explanations, or comments.

### Problem:
def find_Odd_Pair(A,N):
    '''
    Write a python function to count the pairs with xor as an odd number.
    '''

### Reasoning Steps:
1. XOR of two numbers is odd only when one is odd and the other is even.
2. Count how many numbers in A are odd and how many are even.
3. Valid pairs = odd_count * even_count.
4. Return that value.

### Solution:
```python
def find_Odd_Pair(A, N):
    count = 0
    for i in range(N):
        for j in range(i + 1, N):
            if (A[i] ^ A[j]) % 2 != 0:
                count += 1
    return count
```
    
### Problem:
{question}

### Reasoning Steps:
{previous_steps}

### Solution:
"""


vllm_py_reasoning_prompt = """You are a Python coding expert. Read the problem and generate clear step-by-step reasoning.

### Problem:
Write a function find_Odd_Pair(A, N) that returns the number of pairs (i, j) such that A[i] ^ A[j] is odd.

### Reasoning Steps:
1. XOR of two numbers is odd only when one is odd and the other is even.
2. Count how many numbers in A are odd and how many are even.
3. Valid pairs = odd_count * even_count.
4. Return that value.

### Problem:
{question}

### Reasoning Steps:
{previous_steps}
"""

vllm_py_remain_steps_prompt = vllm_py_reasoning_prompt


vllm_py_rephrase_prompt = """You are a Python coding expert. Rewrite the given programming problem in a clearer and more organized way.

Requirements:
1. Clearly describe the input, the expected output, and the goal of the task.
2. Consider and mention possible boundary cases.
3. Present the rewritten problem in a structured and professional format.
4. The refined description should be easy to understand and use consistent formatting.

### Original Problem:
Write a function to find all words that are at least four characters long in a string by using regex.

### Refined Problem:
You are given a string that contains multiple words separated by whitespace.
Identify all words that have a length of four characters or more by using regular expressions.
Return these words as a list, keeping the original order.
Treat punctuation and special characters as characters that should not affect the identification of words.
If no word satisfies the length requirement, return an empty list.

### Original Problem:
{question}

### Refined Problem:
"""


vllm_py_cpd_prompt = """You are a Python coding expert. Decompose the problem using the four required steps.

### Problem:
def has_unique_chars(s):
    '''
    Write a function that returns True if all characters in the string are unique, otherwise False.
    Example: has_unique_chars("abc") == True
    '''

### Decomposition Steps:
1. Input Analysis:
    The input is a string. It can be an empty string, a single character, or a string that contains letters, digits, spaces, or special characters.
2. Output Definition:
    The function should return a boolean value. Returning True means every character appears only once. Returning False means at least one character appears more than once.
3. Function Decomposition:
    Start by examining each character in the string.  
    Keep a set to record characters that have already been seen.  
    If a character appears again, return False immediately.  
    If the entire string is checked with no repetition, return True.
4. Boundary Conditions:
    An empty string should return True because there are no characters to repeat.  
    A string with only one character should also return True.  
    Spaces and special characters should be treated as normal characters and checked for repetition in the same way.

### Problem:
{question}

### Decomposition Steps:
{previous_steps}
"""