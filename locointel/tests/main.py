import pandas as pd

signal = pd.read_csv("RMS_SIGNAL_DATA.csv")
fault = pd.read_csv("RMS_FAULTDATA.csv")

print(signal.shape)
print(fault.shape)

# fault_31604 = fault[fault['locoid'] == 31604 ]
# signal_31604 = signal[signal['locoid'] == 31604 ]

# fault_31604.to_csv('31604_fault.csv' , index=False)
# signal_31604.to_csv('31604_signal.csv' , index=False)

pd1 = pd.read_csv("31604_fault.csv")
pd2 = pd.read_csv("31604_signal.csv")

print(pd1.shape)
print(pd2.shape)

#filtering on basis of failure time
common_time = pd.merge(pd1 , pd2 , left_on = ['faulttime'] , right_on = ['devicetime'] , how ='inner')
common_time.to_csv('common_time.csv', index=False)
