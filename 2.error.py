import re
import pandas as pd

# Generate a Mock Log File 
mock_log_data = """
2026-07-14 08:00:12 [AuthService] INFO: User login attempt successful for user_id=402.
2026-07-14 08:02:45 [Database] WARNING: Connection pool reaching 90% capacity limit.
2026-07-14 08:03:11 [AuthService] ERROR: Failed password attempt limit exceeded. Account locked.
2026-07-14 08:05:22 [PaymentGateway] ERROR: API timeout during transaction processing.
2026-07-14 08:06:01 [Database] ERROR: Connection timeout on query 'SELECT * FROM users'.
2026-07-14 08:10:14 [AuthService] WARNING: Slow response time detected (1200ms).
2026-07-14 08:12:30 [Inventory] INFO: Stock level checked for item_id=9031.
2026-07-14 08:15:45 [PaymentGateway] ERROR: Card verification failed (Incorrect CVV).
2026-07-14 08:18:19 [Database] WARNING: Slow query detected on 'orders' table.
2026-07-14 08:20:00 [NotificationService] WARNING: SMS gateway queue is backing up.
2026-07-14 08:22:15 [AuthService] ERROR: Invalid token parsing attempt.
2026-07-14 08:25:33 [Database] ERROR: Deadlock detected, transaction aborted.
"""

with open('app.log', 'w') as f:
    f.write(mock_log_data.strip())

print(" Generated 'app.log' ")


# Parse Log Files using Regex 
log_file_path = 'app.log'
parsed_data = []

# Regex breakdown:
# (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}): Captures timestamp
# \[(\w+)\]: Captures module name inside square brackets 
# (ERROR|WARNING): Filters and captures only log levels we care about
# (.*): Captures everything after the level as the message
log_pattern = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[(\w+)\] (ERROR|WARNING): (.*)')

with open(log_file_path, 'r') as file:
    for line in file:
        match = log_pattern.search(line)
        if match:
            timestamp, module, level, message = match.groups()
            parsed_data.append({
                'Timestamp': timestamp,
                'Module': module,
                'LogLevel': level,
                'Message': message
            })

# Convert parsed data into a Pandas DataFrame
df = pd.DataFrame(parsed_data)


# Compute Error and Warning Frequency 
# Group by Module and LogLevel, then count occurrences
frequency_report = (
    df.groupby(['Module', 'LogLevel'])
    .size()
    .reset_index(name='Frequency')
    .sort_values(by='Frequency', ascending=False)
)


#  Export Report to CSV 
csv_output_path = 'log_analysis_report.csv'
frequency_report.to_csv(csv_output_path, index=False)

print(f"Successfully generated frequency report and saved to '{csv_output_path}'.\n")


# Output Summary Table to Console 
print("--- LOG ANALYSIS REPORT ---")
print(frequency_report.to_string(index=False))