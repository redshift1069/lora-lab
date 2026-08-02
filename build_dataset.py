import json
import sys

base_path = "/home/redshift/lora-lab"


def build_examples():
    return [
        {
            "instruction": "How do I list all running instances in OpenStack?",
            "response": "openstack server list --status ACTIVE",
        },
        {
            "instruction": "Create a new project called demo.",
            "response": "openstack project create demo",
        },
        {
            "instruction": "Add a user named alice to the demo project with admin role.",
            "response": "openstack role add --user alice --project demo admin",
        },
        {
            "instruction": "Create a network named private with a 10.0.0.0/24 subnet.",
            "response": "openstack network create private\nopenstack subnet create --network private --subnet-range 10.0.0.0/24 private-subnet",
        },
        {
            "instruction": "Launch a cirros VM called web01 using flavor m1.tiny.",
            "response": "openstack server create --flavor m1.tiny --image cirros --network private web01",
        },
        {
            "instruction": "Allow SSH (port 22) in the default security group.",
            "response": "openstack security group rule create --proto tcp --dst-port 22 default",
        },
        {
            "instruction": "Associate a floating IP to instance web01.",
            "response": "openstack server add floating ip web01 203.0.113.10",
        },
        {
            "instruction": "Create a 10GB cinder volume named data.",
            "response": "openstack volume create --size 10 data",
        },
        {
            "instruction": "Attach volume data to server web01.",
            "response": "openstack server add volume web01 data",
        },
        {
            "instruction": "Show the details of image cirros.",
            "response": "openstack image show cirros",
        },
        {
            "instruction": "How do I create a keypair named mykey?",
            "response": "openstack keypair create mykey > mykey.pem\nchmod 600 mykey.pem",
        },
        {
            "instruction": "List all flavors available.",
            "response": "openstack flavor list",
        },
        {
            "instruction": "Create a user called bob with password secret123.",
            "response": "openstack user create --password secret123 bob",
        },
        {
            "instruction": "List all volumes attached to server db01.",
            "response": "openstack volume list --server db01",
        },
        {
            "instruction": "Delete the instance called test-vm.",
            "response": "openstack server delete test-vm",
        },
        {
            "instruction": "Show the current quota for project demo.",
            "response": "openstack quota show --project demo",
        },
        {
            "instruction": "Create a snapshot of instance web01 called web-snapshot.",
            "response": "openstack server image create --name web-snapshot web01",
        },
        {
            "instruction": "List all networks in the current project.",
            "response": "openstack network list",
        },
        {
            "instruction": "How do I ping a floating IP 203.0.113.10 from a server?",
            "response": "openstack server add floating ip server 203.0.113.10\nssh cirros@203.0.113.10",
        },
        {
            "instruction": "Create a router called router1 connected to the private network.",
            "response": "openstack router create router1\nopenstack router add subnet router1 private-subnet",
        },
        {
            "instruction": "List the security groups in the project.",
            "response": "openstack security group list",
        },
        {
            "instruction": "Create a flavor called m1.medium with 4GB RAM, 2 vCPUs, 40GB disk.",
            "response": "openstack flavor create --ram 4096 --vcpus 2 --disk 40 m1.medium",
        },
        {
            "instruction": "Show status of all OpenStack compute services.",
            "response": "openstack compute service list",
        },
        {
            "instruction": "Create an object store container called backups.",
            "response": "openstack container create backups",
        },
        {
            "instruction": "Upload file /tmp/data.csv to the backups container.",
            "response": "openstack object create backups /tmp/data.csv",
        },
    ]


def format_prompt(instruction: str) -> str:
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def main():
    examples = build_examples()
    records = []
    for ex in examples:
        records.append(
            {
                "instruction": ex["instruction"],
                "response": ex["response"],
                "text": format_prompt(ex["instruction"]) + ex["response"],
            }
        )
    out_path = f"{base_path}/openstack_instructions.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} training examples to {out_path}")
    print("Sample record:")
    print(json.dumps(records[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
