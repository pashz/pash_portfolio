import React from "react";
import { useQuery } from "@tanstack/react-query";
import axios from "axios";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { Activity, DollarSign, CheckCircle, AlertCircle, Cpu } from "lucide-react";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000/api/v1";

interface DashboardData {
  overview: {
    total_agents: number;
    total_tasks: number;
    success_rate: number;
    failure_rate: number;
    total_cost_usd: number;
  };
  daily_costs: Array<{ date: string; cost: number }>;
  agent_status_distribution: Record<string, number>;
}

const Dashboard: React.FC = () => {
  const { data, isLoading } = useQuery<DashboardData>({
    queryKey: ["dashboard"],
    queryFn: async () => {
      const res = await axios.get(`${API_URL}/analytics/dashboard`);
      return res.data;
    },
  });

  if (isLoading) return <div className="p-8 text-center">Loading dashboard...</div>;
  if (!data) return <div className="p-8 text-center text-red-500">Failed to load dashboard</div>;

  const { overview, daily_costs } = data;

  const stats = [
    { label: "Total Agents", value: overview.total_agents, icon: Cpu, color: "text-blue-600" },
    { label: "Total Tasks", value: overview.total_tasks, icon: Activity, color: "text-green-600" },
    { label: "Success Rate", value: `${(overview.success_rate * 100).toFixed(1)}%`, icon: CheckCircle, color: "text-emerald-600" },
    { label: "Total Cost", value: `$${overview.total_cost_usd.toFixed(2)}`, icon: DollarSign, color: "text-amber-600" },
  ];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold text-gray-900">Platform Dashboard</h1>
        <span className="text-sm text-gray-500">Real-time monitoring</span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {stats.map((stat) => (
          <div key={stat.label} className="bg-white rounded-lg shadow p-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-gray-600">{stat.label}</p>
                <p className="text-2xl font-bold text-gray-900 mt-1">{stat.value}</p>
              </div>
              <stat.icon className={`w-8 h-8 ${stat.color}`} />
            </div>
          </div>
        ))}
      </div>

      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-lg font-semibold text-gray-900 mb-4">Daily Cost Trend (7 Days)</h2>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={daily_costs}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="date" />
            <YAxis />
            <Tooltip formatter={(value: number) => [`$${value.toFixed(2)}`, "Cost"]} />
            <Line type="monotone" dataKey="cost" stroke="#3b82f6" strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-lg font-semibold text-gray-900 mb-4">Agent Status Distribution</h2>
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          {Object.entries(data.agent_status_distribution).map(([status, count]) => (
            <div key={status} className="text-center p-4 bg-gray-50 rounded-lg">
              <p className="text-2xl font-bold text-gray-900">{count}</p>
              <p className="text-sm text-gray-600 capitalize">{status}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export default Dashboard;
