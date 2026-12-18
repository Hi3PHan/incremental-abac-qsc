import algo.ReBACMiner;
import util.*;
import java.io.*;
import java.util.*;

/** Direct entrypoints avoid original Windows-only CLI paths. No miner patches. */
public class ResearchNativeBridge {
  public static void main(String[] args) throws Exception {
    Config c=new Config();
    ReBACMiner.readConfiguration(args[5],c);
    long start=System.nanoTime();
    Parser.parseInputFile(args[1],c);
    c.getRuleModel().clear();
    ReBACMiner.computeClassAttrDomainSizes(c);
    double prep=(System.nanoTime()-start)/1e9;
    start=System.nanoTime();
    LinkedList<Rule> rules;
    if(args[0].equals("greedy")) {
      Object[] values={c,false,c.getSubConstraintExtraDistance(),c.getResConstraintExtraDistance(),
        c.getTotalConstraintLengthPathLimit(),c.getSubConditionPathLimit(),c.getResConditionPathLimit(),
        c.getNumConstraintLimit(),c.getIsOneConditionPerPathRestricted(),c.getRemoveConditionThreshold(),
        c.getLimitConstraintSizeAll(),c.getLimitConstraintSizeHalf(),0.0,0.0,false,1000};
      java.lang.reflect.Method method=null;
      for(java.lang.reflect.Method m:ReBACMiner.class.getMethods())
        if(m.getName().equals("mineReBACPolicy"))method=m;
      if(method==null)throw new IllegalStateException("Greedy entrypoint unavailable");
      rules=(LinkedList<Rule>)((Pair)method.invoke(null,values)).getFirst();
    } else {
      rules=new LinkedList<>();
      Parser.class.getMethod("parseInputRulesFile",String.class,Config.class,LinkedList.class).invoke(null,args[6],c,rules);
      for(Rule r:rules) {
        r.setCoveredUP(ReBACMiner.computeCoveredUP(r,c));
        r.setQuality(ReBACMiner.computeRuleQuality(r,c.getUPList(),c));
      }
      if(!ReBACMiner.sanityCheck(rules,c))throw new IllegalStateException("DTRM tree phase not equivalent to ACL");
      ReBACMiner.mergeRules(rules,c,new int[2],0.0);
      ReBACMiner.simplifyRules(rules,c,false,c.getRemoveConditionThreshold(),new int[10],0.0);
    }
    double mining=(System.nanoTime()-start)/1e9;
    Set<String> permissions=new TreeSet<>();int wsc=0;
    try(PrintWriter out=new PrintWriter(args[2])) {
      for(Rule r:rules) {
        out.println(r.toString());wsc+=r.getWSC();
        for(Triple<String,String,String> t:ReBACMiner.computeCoveredUP(r,c))
          permissions.add(t.getFirst()+"\t"+t.getSecond()+"\t"+t.getThird());
      }
    }
    try(PrintWriter out=new PrintWriter(args[3])){for(String p:permissions)out.println(p);}
    try(PrintWriter out=new PrintWriter(args[4])) {
      out.println("{\"mining_seconds\":"+mining+",\"author_preparation_seconds\":"+prep+",\"author_wsc\":"+wsc+"}");
    }
  }
}
