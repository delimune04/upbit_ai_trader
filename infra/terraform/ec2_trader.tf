# Placeholder Terraform module boundary for the 24/7 CPU trader instance.
# Fill VPC, AMI, key pair and IAM details before applying in production.

variable "trader_instance_type" {
  type    = string
  default = "t3.small"
}
