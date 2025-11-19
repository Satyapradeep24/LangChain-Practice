from pydantic import BaseModel, EmailStr, Field
from typing import  Optional

class Student(BaseModel):
    name:str='Pradeep'
    age:Optional[int]=None
    email:EmailStr
    cgpa:float=Field(gt=0, lt=10, description="a decimal value which represents the CGPA")
    first_name:str=Field(min_length=1, max_length=6, default="default_value")


new_student={'name':"Pradeep", 'age':'90', 'email':"abc@gnail.com", 'cgpa':9}
student=Student(**new_student)    


student_dict=dict(student)
print(student_dict['age'])

student_json=student.model_dump_json()
print(student_json)